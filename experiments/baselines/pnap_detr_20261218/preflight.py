"""Validate the official DETR checkpoint, native decoding and input gradient."""

from common import BASE, RUN, read, runtime, write

runtime()
import torch
from detr_backend import DETRBackend
from utils.dataloaders import create_dataloader
from utils.general import check_dataset


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = DETRBackend("cuda:6")
    config = read(BASE / "protocol.json")
    _, dataset = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 1, 32,
                                   workers=0, shuffle=False, preprocess="advpatch")
    image, targets, path, shapes = dataset[0]
    images = (image.float()/255)[None].to("cuda:6").requires_grad_(True)
    output = model(images)
    assert output["pred_logits"].shape == (1, 100, 92) and output["pred_boxes"].shape == (1, 100, 4)
    loss = output["pred_logits"].softmax(-1)[..., 1].amax(1).mean()
    gradient = torch.autograd.grad(loss, images)[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    with torch.no_grad():
        native = model.postprocessor(output, torch.tensor([[640, 640]], device=images.device))[0]
        predictions = model.predict(images)[0]
        expected = (native["labels"] == 1) & (native["scores"] >= model.conf_threshold)
        assert torch.allclose(native["boxes"][expected], predictions[predictions[:, 5] == 0, :4], atol=1e-4, rtol=0)
        assert torch.allclose(native["scores"][expected], predictions[predictions[:, 5] == 0, 4], atol=1e-7, rtol=0)
    result = {"passed": True, "model": "official DETR-R50", "image": path,
              "person_loss": float(loss), "image_gradient_norm": float(gradient.norm()),
              "native_predictions": len(predictions), "person_predictions": int((predictions[:, 5] == 0).sum()),
              "strict_official_state_loaded": True, "native_postprocess_equivalent": True}
    write(RUN / "evidence/backend_preflight.json", result)
    print(result)


if __name__ == "__main__":
    main()
