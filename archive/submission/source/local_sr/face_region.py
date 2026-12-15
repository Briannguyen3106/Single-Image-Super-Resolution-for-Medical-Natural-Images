"""User-selected rectangles in EXIF-oriented input image pixels."""

MAX_FACE_REGIONS = 10


def validate_face_region(values, size):
    if values is None:
        return None
    if (not isinstance(values, (tuple, list)) or len(values) != 4
            or any(type(value) is not int for value in values)):
        raise ValueError("Vùng mặt phải có bốn tọa độ nguyên x0, y0, x1, y1.")
    x0, y0, x1, y1 = values
    width, height = size
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Vùng mặt phải nằm hoàn toàn trong ảnh đầu vào.")
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("Hãy khoanh vùng rộng ít nhất 8 pixel mỗi chiều, có một ít viền quanh mặt.")
    return x0, y0, x1, y1


def validate_face_regions(values, size):
    if values is None:
        return ()
    if not isinstance(values, (tuple, list)) or len(values) > MAX_FACE_REGIONS:
        raise ValueError(f"Chỉ chọn tối đa {MAX_FACE_REGIONS} vùng mặt mỗi lượt.")
    regions = []
    for values_in_region in values:
        region = validate_face_region(values_in_region, size)
        if region is None:
            raise ValueError("Mỗi vùng mặt cần đủ bốn tọa độ.")
        for old in regions:
            if region[0] < old[2] and old[0] < region[2] and region[1] < old[3] and old[1] < region[3]:
                raise ValueError("Các vùng mặt đang chồng lên nhau. Hãy khoanh riêng từng mặt hoặc xóa vùng trùng.")
        regions.append(region)
    return tuple(regions)
