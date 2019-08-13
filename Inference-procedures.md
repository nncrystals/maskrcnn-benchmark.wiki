# Load the model
## Load the configuration file 
```python
cfg.merge_from_file(conf.config_file)
cfg.freeze()
```
## Load model from the configuration file
```python
model = build_detection_model(cfg)
model.to(cfg.MODEL.DEVICE)
```

## Load checkpoint (weights)
Note: even though the absolute path to the weight file is provided, the output_dir cannot be empty as well! Just use the one in the configuration.
```python
output_dir = self.cfg.OUTPUT_DIR
checkpointer = DetectronCheckpointer(self.cfg, self.model, save_dir=output_dir)
_ = checkpointer.load(self.conf.weight_file)
```

## Put model into evaluation mode
```python
self.model.eval()
```

# Create custom data loader
The data loaders in the project are specifically designed for the well-known datasets. Here a simple in-memory data loader should be implemented. Refer to `[memory_files.py](https://github.com/nncrystals/maskrcnn-benchmark/blob/master/inference/memory_files.py)` for details.

The dataset's `__getitem__` should return a **transformed (resize, normalization, etc.), un-padded (to the divisibility), and un-transferred(do not call `.to` because of multiprocessing) tensor**. The `collator` function in data loader should invoke `to_image_list` with the configured data divisibility. The collator will merge the tensors (which are passed in as a list) and yield a padded `ImageList` object.

Do not pad the image by yourself! The size of un-padded resized images is stored in `ImageList.image_sizes` but the `ImageList.tensors` will have a shape of padded resized images! If you are experiencing the result shifting along the padded axis, this is probably the reason. Normally, either dimension in the image_sizes should be less than the corresponding tensor.shape.


# Do inference
Note that the `ImageList` object should be transferred to the same device as the model.
```python
for batch_i, (input_imgs) in enumerate(dataloader):
    with torch.no_grad():
        output = self.model(input_imgs.to(self.device))
    if len(output):
        output = [o.to(cpu_device) for o in output]
        detections_list.extend(output)
```

# Result extraction
Create a masker object for mask recovery
``` python
masker = Masker(threshold=0.5, padding=1)
```
The result of inference is an bounding_box object (but mask and extra information will also be stored). Resize the detections to the image shape
``` python
detections = detections.resize(image_shape) #(w, h)
```
Compute mask (use the small mask, find the mask in original size)
```
masks = masker(masks.expand(1, -1, -1, -1, -1), detections)
masks = masks[0]
```
Encode RLE
``` python
rles = [
    mask_util.encode(np.array(mask[0, :, :, np.newaxis], order="F"))[0]
    for mask in masks
]
for rle in rles:
    rle["counts"] = rle["counts"].decode("utf-8")
```

