def default_init_weights(module_list, scale=1):
    """Initialize network weights.

    Args:
        module_list (list[nn.Module] | nn.Module): Modules to be initialized.
        scale (float): Scale initialized weights, especially for residual
            blocks.
    """
    if not isinstance(module_list, list):
        module_list = [module_list]
    for module in module_list:
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, _BatchNorm):
                init.constant_(m.weight, 1)
                init.constant_(m.bias.data, 0.0)

def make_layer(basic_block, num_basic_block, **kwarg):
    """Make layers by stacking the same blocks.

    Args:
        basic_block (nn.module): nn.module class for basic block.
        num_basic_block (int): number of blocks.

    Returns:
        nn.Sequential: Stacked blocks in nn.Sequential.
    """
    layers = []
    for _ in range(num_basic_block):
        layers.append(basic_block(**kwarg))
    return nn.Sequential(*layers)

class ResidualBlockNoBN(nn.Module):
    """Residual block without BN.

    It has a style of:
        ---Conv-ReLU-Conv-+-
         |________________|

    Args:
        num_feat (int): Channel number of intermediate features.
            Default: 64.
        res_scale (float): Residual scale. Default: 1.
        pytorch_init (bool): If set to True, use pytorch default init,
            otherwise, use default_init_weights. Default: False.
    """

    def __init__(self, num_feat=64, res_scale=1, pytorch_init=False):
        super(ResidualBlockNoBN, self).__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

        if not pytorch_init:
            default_init_weights([self.conv1, self.conv2], 0.1)

    def forward(self, x):
        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity + out * self.res_scale

class MSRResNet(nn.Module):
    """Modified SRResNet.

    A compacted version modified from SRResNet in
    "Photo-Realistic Single Image Super-Resolution Using a Generative
    Adversarial Network"
    It uses residual blocks without BN, similar to EDSR.
    Currently, it supports x2, x3 and x4 upsampling scale factor.

    Args:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_out_ch (int): Channel number of outputs. Default: 3.
        num_feat (int): Channel number of intermediate features.
            Default: 64.
        num_block (int): Block number in the body network. Default: 16.
        upscale (int): Upsampling factor. Support x2, x3 and x4.
            Default: 4.
    """

    def __init__(self,
                 num_in_ch=3,
                 num_out_ch=3,
                 num_feat=64,
                 num_block=16,
                 upscale=4):
        super(MSRResNet, self).__init__()
        self.upscale = upscale

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(
            ResidualBlockNoBN, num_block, num_feat=num_feat)

                    
        if self.upscale in [2, 3]:
            self.upconv1 = nn.Conv2d(num_feat,
                                     num_feat * self.upscale * self.upscale, 3,
                                     1, 1)
            self.pixel_shuffle = nn.PixelShuffle(self.upscale)
        elif self.upscale == 4:
            self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
            self.upconv2 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
            self.pixel_shuffle = nn.PixelShuffle(2)

        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

                             
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

                        
        default_init_weights(
            [self.conv_first, self.upconv1, self.conv_hr, self.conv_last], 0.1)
        if self.upscale == 4:
            default_init_weights(self.upconv2, 0.1)

    def forward(self, x):
        feat = self.lrelu(self.conv_first(x))
        out = self.body(feat)

        if self.upscale == 4:
            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
            out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        elif self.upscale in [2, 3]:
            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))

        out = self.conv_last(self.lrelu(self.conv_hr(out)))
        base = F.interpolate(
            x, scale_factor=self.upscale, mode='bilinear', align_corners=False)
        out += base
        return out

# BasicSR discriminator adapter, Apache-2.0, commit 8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a
class VGGStyleDiscriminator(nn.Module):
    """VGG style discriminator with input size 128 x 128 or 256 x 256.

    It is used to train SRGAN, ESRGAN, and VideoGAN.

    Args:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_feat (int): Channel number of base intermediate features.Default: 64.
    """

    def __init__(self, num_in_ch, num_feat, input_size=128):
        super(VGGStyleDiscriminator, self).__init__()
        self.input_size = input_size
        assert self.input_size == 128 or self.input_size == 256, (
            f'input size must be 128 or 256, but received {input_size}')

        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)

        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)

        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)

        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        if self.input_size == 256:
            self.conv5_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
            self.bn5_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
            self.conv5_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
            self.bn5_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)
        self.linear2 = nn.Linear(100, 1)

                             
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        assert x.size(2) == self.input_size, (f'Input size must be identical to input_size, but received {x.size()}.')

        feat = self.lrelu(self.conv0_0(x))
        feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))                           

        feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))
        feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))                           

        feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))
        feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))                           

        feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))
        feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))                            

        feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))
        feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))                            

        if self.input_size == 256:
            feat = self.lrelu(self.bn5_0(self.conv5_0(feat)))
            feat = self.lrelu(self.bn5_1(self.conv5_1(feat)))                             

                              
        feat = feat.view(feat.size(0), -1)
        feat = self.lrelu(self.linear1(feat))
        out = self.linear2(feat)
        return out

class PerceptualVGG19(nn.Module):
    def __init__(self):
        super().__init__()
        if VGG_SOURCE is not None:
            from torchvision.models.vgg import make_layers, cfgs
            self.features = make_layers(cfgs['E'])[:35]
            weights = torch.load(VGG_SOURCE,map_location='cpu',weights_only=True)
            self.features.load_state_dict(weights,strict=True)
            del weights
        else:
            from torchvision.models import vgg19, VGG19_Weights
            self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35]
        self.features.requires_grad_(False).eval()
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1,3,1,1))

    def forward(self, image):
        return self.features((image-self.mean)/self.std)

MODEL_SOURCE = 'def default_init_weights(module_list, scale=1):\n    """Initialize network weights.\n\n    Args:\n        module_list (list[nn.Module] | nn.Module): Modules to be initialized.\n        scale (float): Scale initialized weights, especially for residual\n            blocks.\n    """\n    if not isinstance(module_list, list):\n        module_list = [module_list]\n    for module in module_list:\n        for m in module.modules():\n            if isinstance(m, nn.Conv2d):\n                init.kaiming_normal_(m.weight, a=0, mode=\'fan_in\')\n                m.weight.data *= scale\n                if m.bias is not None:\n                    m.bias.data.zero_()\n            elif isinstance(m, nn.Linear):\n                init.kaiming_normal_(m.weight, a=0, mode=\'fan_in\')\n                m.weight.data *= scale\n                if m.bias is not None:\n                    m.bias.data.zero_()\n            elif isinstance(m, _BatchNorm):\n                init.constant_(m.weight, 1)\n                init.constant_(m.bias.data, 0.0)\n\ndef make_layer(basic_block, num_basic_block, **kwarg):\n    """Make layers by stacking the same blocks.\n\n    Args:\n        basic_block (nn.module): nn.module class for basic block.\n        num_basic_block (int): number of blocks.\n\n    Returns:\n        nn.Sequential: Stacked blocks in nn.Sequential.\n    """\n    layers = []\n    for _ in range(num_basic_block):\n        layers.append(basic_block(**kwarg))\n    return nn.Sequential(*layers)\n\nclass ResidualBlockNoBN(nn.Module):\n    """Residual block without BN.\n\n    It has a style of:\n        ---Conv-ReLU-Conv-+-\n         |________________|\n\n    Args:\n        num_feat (int): Channel number of intermediate features.\n            Default: 64.\n        res_scale (float): Residual scale. Default: 1.\n        pytorch_init (bool): If set to True, use pytorch default init,\n            otherwise, use default_init_weights. Default: False.\n    """\n\n    def __init__(self, num_feat=64, res_scale=1, pytorch_init=False):\n        super(ResidualBlockNoBN, self).__init__()\n        self.res_scale = res_scale\n        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)\n        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)\n        self.relu = nn.ReLU(inplace=True)\n\n        if not pytorch_init:\n            default_init_weights([self.conv1, self.conv2], 0.1)\n\n    def forward(self, x):\n        identity = x\n        out = self.conv2(self.relu(self.conv1(x)))\n        return identity + out * self.res_scale\n\nclass MSRResNet(nn.Module):\n    """Modified SRResNet.\n\n    A compacted version modified from SRResNet in\n    "Photo-Realistic Single Image Super-Resolution Using a Generative\n    Adversarial Network"\n    It uses residual blocks without BN, similar to EDSR.\n    Currently, it supports x2, x3 and x4 upsampling scale factor.\n\n    Args:\n        num_in_ch (int): Channel number of inputs. Default: 3.\n        num_out_ch (int): Channel number of outputs. Default: 3.\n        num_feat (int): Channel number of intermediate features.\n            Default: 64.\n        num_block (int): Block number in the body network. Default: 16.\n        upscale (int): Upsampling factor. Support x2, x3 and x4.\n            Default: 4.\n    """\n\n    def __init__(self,\n                 num_in_ch=3,\n                 num_out_ch=3,\n                 num_feat=64,\n                 num_block=16,\n                 upscale=4):\n        super(MSRResNet, self).__init__()\n        self.upscale = upscale\n\n        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)\n        self.body = make_layer(\n            ResidualBlockNoBN, num_block, num_feat=num_feat)\n\n                    \n        if self.upscale in [2, 3]:\n            self.upconv1 = nn.Conv2d(num_feat,\n                                     num_feat * self.upscale * self.upscale, 3,\n                                     1, 1)\n            self.pixel_shuffle = nn.PixelShuffle(self.upscale)\n        elif self.upscale == 4:\n            self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)\n            self.upconv2 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)\n            self.pixel_shuffle = nn.PixelShuffle(2)\n\n        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)\n        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)\n\n                             \n        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)\n\n                        \n        default_init_weights(\n            [self.conv_first, self.upconv1, self.conv_hr, self.conv_last], 0.1)\n        if self.upscale == 4:\n            default_init_weights(self.upconv2, 0.1)\n\n    def forward(self, x):\n        feat = self.lrelu(self.conv_first(x))\n        out = self.body(feat)\n\n        if self.upscale == 4:\n            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))\n            out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))\n        elif self.upscale in [2, 3]:\n            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))\n\n        out = self.conv_last(self.lrelu(self.conv_hr(out)))\n        base = F.interpolate(\n            x, scale_factor=self.upscale, mode=\'bilinear\', align_corners=False)\n        out += base\n        return out\n\n# BasicSR discriminator adapter, Apache-2.0, commit 8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a\nclass VGGStyleDiscriminator(nn.Module):\n    """VGG style discriminator with input size 128 x 128 or 256 x 256.\n\n    It is used to train SRGAN, ESRGAN, and VideoGAN.\n\n    Args:\n        num_in_ch (int): Channel number of inputs. Default: 3.\n        num_feat (int): Channel number of base intermediate features.Default: 64.\n    """\n\n    def __init__(self, num_in_ch, num_feat, input_size=128):\n        super(VGGStyleDiscriminator, self).__init__()\n        self.input_size = input_size\n        assert self.input_size == 128 or self.input_size == 256, (\n            f\'input size must be 128 or 256, but received {input_size}\')\n\n        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)\n        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)\n        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)\n\n        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)\n        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)\n        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)\n        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)\n\n        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)\n        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)\n        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)\n        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)\n\n        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)\n        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)\n        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)\n        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)\n\n        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)\n        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)\n        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)\n        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)\n\n        if self.input_size == 256:\n            self.conv5_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)\n            self.bn5_0 = nn.BatchNorm2d(num_feat * 8, affine=True)\n            self.conv5_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)\n            self.bn5_1 = nn.BatchNorm2d(num_feat * 8, affine=True)\n\n        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)\n        self.linear2 = nn.Linear(100, 1)\n\n                             \n        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)\n\n    def forward(self, x):\n        assert x.size(2) == self.input_size, (f\'Input size must be identical to input_size, but received {x.size()}.\')\n\n        feat = self.lrelu(self.conv0_0(x))\n        feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))                           \n\n        feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))\n        feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))                           \n\n        feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))\n        feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))                           \n\n        feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))\n        feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))                            \n\n        feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))\n        feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))                            \n\n        if self.input_size == 256:\n            feat = self.lrelu(self.bn5_0(self.conv5_0(feat)))\n            feat = self.lrelu(self.bn5_1(self.conv5_1(feat)))                             \n\n                              \n        feat = feat.view(feat.size(0), -1)\n        feat = self.lrelu(self.linear1(feat))\n        out = self.linear2(feat)\n        return out\n\nclass PerceptualVGG19(nn.Module):\n    def __init__(self):\n        super().__init__()\n        if VGG_SOURCE is not None:\n            from torchvision.models.vgg import make_layers, cfgs\n            self.features = make_layers(cfgs[\'E\'])[:35]\n            weights = torch.load(VGG_SOURCE,map_location=\'cpu\',weights_only=True)\n            self.features.load_state_dict(weights,strict=True)\n            del weights\n        else:\n            from torchvision.models import vgg19, VGG19_Weights\n            self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35]\n        self.features.requires_grad_(False).eval()\n        self.register_buffer(\'mean\', torch.tensor([.485, .456, .406]).view(1,3,1,1))\n        self.register_buffer(\'std\', torch.tensor([.229, .224, .225]).view(1,3,1,1))\n\n    def forward(self, image):\n        return self.features((image-self.mean)/self.std)\n'
