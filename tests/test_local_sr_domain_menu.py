"""Guard the domain-specific browser menu, including the CSS hidden behavior."""
from html.parser import HTMLParser
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / 'local_sr' / 'static'


class MethodMenu(HTMLParser):
    def __init__(self):
        super().__init__()
        self.label = None
        self.methods = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'label' and 'data-domains' in attrs:
            self.label = attrs
        elif tag == 'input' and attrs.get('name') == 'methods' and self.label is not None:
            self.methods[attrs['value']] = (self.label['data-domains'],
                                           'hidden' in self.label, 'checked' in attrs)

    def handle_endtag(self, tag):
        if tag == 'label':
            self.label = None


def test_domain_menu_is_disjoint_on_initial_render():
    menu = MethodMenu()
    menu.feed((STATIC / 'index.html').read_text('utf8'))
    assert menu.methods == {
        'srresnet': ('natural', False, False),
        'srgan': ('natural', False, False),
        'srgan_face50k': ('natural', False, True),
        'srresnet_mri_2d': ('mri', True, False),
        'srgan_mri_2d': ('mri', True, False),
        'bicubic': ('natural', False, False),
    }


def test_domain_hidden_attribute_overrides_flex_layout():
    css = (STATIC / 'style.css').read_text('utf8')
    assert '.mode-options label[hidden], [data-domain-only][hidden]{display:none!important}' in css
