# adversarial_shield.py
import io
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import foolbox as fb
import numpy as np
from PIL import Image, ImageFilter
import torch.nn.functional as F

# ---------- Normalization wrapper ----------
class NormalizedModel(nn.Module):
    """Wrap a base model and apply ImageNet normalization inside forward."""
    def __init__(self, base_model, mean=None, std=None):
        super().__init__()
        self.base = base_model
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]
        # register buffers so they move with .to(device)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        # x expected in [0,1]
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        return self.base(x)

# ---------- AdversarialShield ----------
class AdversarialShield:
    def __init__(self, device=None):
        # Device selection
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        # Load base models and wrap with normalization
        base_models = {
            'resnet18': models.resnet18(pretrained=True),
            'vgg16': models.vgg16(pretrained=True),
            'densenet121': models.densenet121(pretrained=True)
        }

        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]

        self.models = {}
        for name, base in base_models.items():
            base.eval()
            wrapped = NormalizedModel(base, mean=mean, std=std).to(self.device).eval()
            self.models[name] = wrapped

        # Foolbox model cache
        self.fmodels = {}

        # Preprocessing for raw PIL -> tensor in [0,1]
        self.to_tensor = T.Compose([T.Resize((224,224)), T.ToTensor()])

        # For converting tensor -> PIL
        self.to_pil = T.ToPILImage()

    # ---------- helper ----------
    def _get_fmodel(self, model_name):
        if model_name not in self.fmodels:
            # bounds=(0,1) because our inputs are in [0,1] before normalization wrapper
            fmodel = fb.PyTorchModel(self.models[model_name], bounds=(0,1), device=self.device)
            self.fmodels[model_name] = fmodel
        return self.fmodels[model_name]

    # ---------- predict ----------
    def predict(self, image, model_name):
        """
        image: PIL.Image (RGB) or tensor (1,C,H,W) in [0,1]
        returns: (pred_index(int), confidence(float), input_tensor_on_device)
        """
        if isinstance(image, Image.Image):
            img_t = self.to_tensor(image).unsqueeze(0)  # 1,C,H,W in [0,1]
        else:
            # assume tensor-like
            img_t = image.unsqueeze(0) if image.dim() == 3 else image

        img_t = img_t.to(self.device)
        model = self.models[model_name]
        with torch.no_grad():
            logits = model(img_t)  # wrapper normalizes inside
            probs = F.softmax(logits, dim=1)
            conf, idx = probs.max(dim=1)
        return int(idx.item()), float(conf.item()), img_t

    # ---------- generate adversary ----------
    def generate_adversary(self, image_tensor, model_name, attack_type, epsilon):
        """
        image_tensor: torch tensor (1,C,H,W) in [0,1] on device
        model_name: str
        attack_type: 'FGSM'|'PGD'|'CW'
        epsilon: float -> user-specified attack strength
        returns CPU tensor (1,C,H,W) in [0,1]
        """
        device = self.device
        model = self.models[model_name]
        fmodel = self._get_fmodel(model_name)

        img = image_tensor.to(device).clamp(0, 1)

        # Get true label
        with torch.no_grad():
            logits = model(img)
            label = torch.argmax(logits, dim=1)

        # Select attack dynamically
        attack_type = attack_type.upper()
        if attack_type == 'FGSM':
            attack = fb.attacks.LinfFastGradientAttack()
            epsilons = [epsilon]
        elif attack_type == 'PGD':
            attack = fb.attacks.LinfPGD(steps=40, abs_stepsize=epsilon / 3)
            epsilons = [epsilon]
        elif attack_type == 'CW':
            attack = fb.attacks.L2CarliniWagnerAttack(steps=100)
            epsilons = [epsilon * 3]  # CW works differently (scale epsilon a bit)
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")

        # Generate adversarial
        advs, _, _ = attack(fmodel, img, label, epsilons=epsilons)
        adv = advs[0]

        if isinstance(adv, np.ndarray):
            adv_t = torch.from_numpy(adv).float().cpu()
        else:
            adv_t = adv.detach().cpu().float()

        adv_t = adv_t.clamp(0, 1)
        return adv_t


    # ---------- purifiers / defenses ----------
    def apply_shield(self, adv_tensor, defense_type="JPEG Compression"):
        """
        adv_tensor: torch tensor (1,C,H,W) in [0,1] (CPU or device)
        defense_type: 'JPEG Compression', 'Gaussian Denoising', 'Autoencoder Purifier'
        returns: purified tensor (1,C,H,W) on CPU in [0,1]
        """
        # Ensure CPU tensor and squeeze batch if needed for PIL conversion
        if torch.is_tensor(adv_tensor):
            t = adv_tensor.detach().cpu()
        else:
            t = torch.tensor(adv_tensor).float().cpu()

        if t.dim() == 4:
            img_t = t.squeeze(0)
        else:
            img_t = t

        # Convert to PIL
        pil = self.to_pil(img_t.clamp(0,1))

        defense_type = defense_type.lower()
        if defense_type.startswith("jpeg"):
            # JPEG compression in-memory
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=60)
            buf.seek(0)
            pil2 = Image.open(buf).convert("RGB")
        elif "gaussian" in defense_type:
            # Gaussian blur / denoise (small radius)
            pil2 = pil.filter(ImageFilter.GaussianBlur(radius=1.0))
        elif "autoencoder" in defense_type:
            # Placeholder autoencoder purifier: do a mild median filter + gaussian
            pil_tmp = pil.filter(ImageFilter.MedianFilter(size=3))
            pil2 = pil_tmp.filter(ImageFilter.GaussianBlur(radius=0.6))
            # (Replace this block with a real AE inference later)
        else:
            # default: identity (no change)
            pil2 = pil

        # back to tensor [0,1]
        to_tensor = T.ToTensor()
        out_t = to_tensor(pil2).unsqueeze(0).float().cpu().clamp(0,1)
        return out_t
