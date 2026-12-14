# Installation
```shell
pip install metadrive-simulator==0.3.0.1
pip install panda3d-simplepbr==0.9
```

MetaDrive's top-down simulator produces a five-channel image. The LightZero wrapper supplies
contiguous `float32` observations in `(5, 84, 84)` order on reset and step, matching the
Sampled EfficientZero configuration.

With a recent protobuf runtime, select the Python implementation to load MetaDrive 0.3.0.1's
generated descriptors.

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    python -m zoo.metadrive.config.metadrive_sampled_efficientzero_config
```
