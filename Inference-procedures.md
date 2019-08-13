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

Do not pad the image by yourself! The size of un-padded resized images is stored in `ImageList.image_sizes` but the `ImageList.tensors` will have a shape of padded resized images! If you are experiencing the result shifting along the padded axis, this is probably the reason.


