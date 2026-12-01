"""Transformaciones de entrenamiento y evaluación para las imágenes."""

import io
import random

import numpy as np
from PIL import Image
from torchvision import transforms as T


class RandomWhiteBalance:
    def __init__(self, strength):
        self.strength = strength

    def __call__(self, image):
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        gains = np.random.uniform(
            1.0 - self.strength, 1.0 + self.strength, size=(1, 1, 3)
        )
        pixels = np.clip(pixels * gains, 0, 255).astype(np.uint8)
        return Image.fromarray(pixels)


class RandomJPEGCompression:
    def __init__(self, quality_range):
        self.quality_range = tuple(quality_range)

    def __call__(self, image):
        buffer = io.BytesIO()
        quality = random.randint(*self.quality_range)
        image.convert("RGB").save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


class RandomGaussianNoise:
    def __init__(self, standard_deviation, probability=0.5):
        self.standard_deviation = standard_deviation
        self.probability = probability

    def __call__(self, tensor):
        if random.random() >= self.probability:
            return tensor
        noise = self.standard_deviation * tensor.new_empty(tensor.shape).normal_()
        return (tensor + noise).clamp(0.0, 1.0)


def build_transforms(profile, config):
    if profile not in ("ligera", "completa"):
        raise ValueError("Perfil de aumento desconocido: " + str(profile))

    size = config["datos"]["tamano_entrada"]
    augmentation = config["aumento"]
    image_mean = config["app"]["normalizacion"]["media"]
    image_std = config["app"]["normalizacion"]["desviacion"]
    geometry = augmentation["geometrico"]
    random_crop = geometry["random_resized_crop"]
    profile_config = augmentation["perfiles"][profile]
    crop_scale = (
        random_crop["escala"]
        if profile == "completa"
        else profile_config["escala"]
    )
    train_transforms = (
        [T.RandomResizedCrop(size, scale=tuple(crop_scale))]
        if random_crop["habilitado"]
        else [T.Resize(size), T.CenterCrop(size)]
    )
    if geometry["flip_horizontal"]:
        train_transforms.append(
            T.RandomHorizontalFlip(p=geometry["flip_horizontal_probabilidad"])
        )

    if profile_config["flip_vertical"] and geometry["flip_vertical"]:
        train_transforms.append(
            T.RandomVerticalFlip(p=geometry["flip_vertical_probabilidad"])
        )
    if geometry["rotaciones_90"]:
        rotations = [
            T.RandomRotation((angle, angle))
            for angle in (0, 90, 180, 270)
        ]
        if profile_config["rotacion_libre"]:
            rotations.append(T.RandomRotation(geometry["rotacion_libre_grados"]))
        rotation_probability = (
            geometry["rotacion_probabilidad"]
            if profile == "completa"
            else profile_config["rotacion_probabilidad"]
        )
        train_transforms.append(
            T.RandomApply([T.RandomChoice(rotations)], p=rotation_probability)
        )

    photo = augmentation["fotometrico"]
    brightness = photo["brillo"] if profile == "completa" else profile_config["brillo"]
    contrast = photo["contraste"] if profile == "completa" else profile_config["contraste"]
    saturation = (
        photo["saturacion"] if profile == "completa" else profile_config["saturacion"]
    )
    white_balance = (
        photo["balance_blancos"]
        if profile == "completa"
        else profile_config["balance_blancos"]
    )
    blur_probability = (
        photo["desenfoque_gaussiano"]
        if profile == "completa"
        else profile_config["desenfoque_probabilidad"]
    )
    jpeg_probability = (
        photo["jpeg_probabilidad"]
        if profile == "completa"
        else profile_config["jpeg_probabilidad"]
    )
    noise = photo["ruido"] if profile == "completa" else profile_config["ruido"]
    noise_probability = (
        photo["ruido_probabilidad"]
        if profile == "completa"
        else profile_config["ruido_probabilidad"]
    )
    train_transforms.append(
        T.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
        )
    )
    if white_balance > 0:
        train_transforms.append(RandomWhiteBalance(white_balance))
    if blur_probability > 0:
        train_transforms.append(
            T.RandomApply(
                [
                    T.GaussianBlur(
                        kernel_size=photo["desenfoque_kernel"],
                        sigma=tuple(photo["desenfoque_sigma"]),
                    )
                ],
                p=blur_probability,
            )
        )
    if jpeg_probability > 0:
        train_transforms.append(
            T.RandomApply(
                [RandomJPEGCompression(photo["jpeg_calidad"])],
                p=jpeg_probability,
            )
        )
    if profile_config["rand_augment"] and augmentation["rand_augment"]["habilitado"]:
        train_transforms.append(
            T.RandAugment(
                num_ops=augmentation["rand_augment"]["num_ops"],
                magnitude=augmentation["rand_augment"]["magnitude"],
            )
        )

    train_transforms.extend(
        [
            T.ToTensor(),
            RandomGaussianNoise(noise, probability=noise_probability),
            T.Normalize(mean=image_mean, std=image_std),
        ]
    )
    validation_transforms = T.Compose(
        [
            T.Resize(config["datos"]["tamano_redimension_validacion"]),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(mean=image_mean, std=image_std),
        ]
    )
    return T.Compose(train_transforms), validation_transforms
