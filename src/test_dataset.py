from seg_dataset import SegDataset

dataset = SegDataset(
    "data/seg/images",
    "data/seg/masks"
)

print("dataset size:", len(dataset))

image, mask = dataset[0]

print("image shape:", image.shape)
print("mask shape:", mask.shape)