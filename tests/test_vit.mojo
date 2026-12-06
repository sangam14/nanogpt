from nanogpt.config import ViTConfig
from nanogpt.data import ImageDataset


def test_vit_config_and_dataset() raises:
    var cfg = ViTConfig.cifar10_default()
    if cfg.num_patches() != 64 or cfg.seq_len() != 65 or cfg.patch_dim() != 48:
        raise Error("Unexpected ViTConfig cifar10_default geometry")

    # Write tiny 2-image (2x2x3) dataset to /tmp
    var imgs = List[UInt8]()
    for i in range(2 * 12):
        imgs.append(UInt8((i * 20) % 256))
    var labels = List[UInt8]()
    labels.append(3)
    labels.append(7)
    with open("/tmp/vit_test_imgs.bin", "w") as f:
        f.write_bytes(imgs)
    with open("/tmp/vit_test_lbls.bin", "w") as f:
        f.write_bytes(labels)

    var ds = ImageDataset.load("/tmp/vit_test_imgs.bin", "/tmp/vit_test_lbls.bin", 2, 3)
    if ds.num_images() != 2:
        raise Error("Expected 2 images")
    var rng: UInt64 = 42
    var batch = ds.get_batch(2, rng)
    if len(batch[0]) != 24 or len(batch[1]) != 2:
        raise Error("Unexpected ImageDataset batch sizes")


def main() raises:
    test_vit_config_and_dataset()
    print("test_vit PASSED!")
