"""
多视角版数据集: 复用 dit_asl 的几何/图像处理, 但 image 改为加载 render_mv/ 的全部4视角, stack 成 [num_views,3,H,W]。
供多视角 LoRA 微调(DinoImageEncoderMV 条件)用。
"""
import os
import glob
import cv2
import numpy as np
import torch
from .dit_asl import (
    AlignedShapeLatentDataset,
    AlignedShapeLatentModule,
    padding,
    read_npz,
    worker_init_fn,
)


class MVShapeLatentDataset(AlignedShapeLatentDataset):
    def decode(self, item):
        uid = item.split("/")[-1]
        render_paths = sorted(glob.glob(os.path.join(item, "render_mv", "*.png")))
        if len(render_paths) == 0:
            raise ValueError(f"no render_mv in {item}")
        surface_npz_path = os.path.join(item, f"geo_data/{uid}_surface.npz")
        surface_data = read_npz(surface_npz_path)
        return {
            "image": render_paths,
            "random_surface": surface_data["random_surface"],
            "sharpedge_surface": surface_data["sharp_surface"],
        }

    def load_render(self, imgs_path):
        # 加载全部视角(不随机取1) → [num_views, 3, H, W]
        images, masks = [], []
        for image_path in imgs_path:
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            assert image.shape[2] == 4, f"need RGBA: {image_path}"
            alpha = image[:, :, 3:4].astype(np.float32) / 255
            fg = image[:, :, :3]
            bg = np.ones_like(fg) * 255
            image = (fg * alpha + bg * (1 - alpha)).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mask = (alpha[:, :, 0] * 255).astype(np.uint8)
            if self.padding:
                h, w = image.shape[:2]
                binary = mask > 0.3
                nz = np.argwhere(binary)
                x_min, y_min = nz.min(axis=0)
                x_max, y_max = nz.max(axis=0)
                image, mask = padding(
                    image[max(x_min - 5, 0):min(x_max + 5, h), max(y_min - 5, 0):min(y_max + 5, w)],
                    mask[max(x_min - 5, 0):min(x_max + 5, h), max(y_min - 5, 0):min(y_max + 5, w)],
                    center=True, padding_ratio_range=self.padding_ratio_range)
            if self.image_transform:
                image = self.image_transform(image)
                mask = np.stack((mask, mask, mask), axis=-1)
                mask = self.image_transform(mask)
            images.append(image)
            masks.append(mask)
        images = torch.stack(images, dim=0)        # [num_views, 3, H, W]
        masks = torch.stack(masks, dim=0)[:, :1]    # [num_views, 1, H, W]
        return images, masks


class MVShapeLatentModule(AlignedShapeLatentModule):
    def _make(self, data_list, image_transform, num_workers):
        ds = MVShapeLatentDataset(
            data_list=data_list,
            cond_stage_key=self.cond_stage_key,
            image_transform=image_transform,
            pc_size=self.pc_size,
            pc_sharpedge_size=self.pc_sharpedge_size,
            sharpedge_label=self.sharpedge_label,
            return_normal=self.return_normal,
            padding=self.padding,
            padding_ratio_range=self.padding_ratio_range,
        )
        return torch.utils.data.DataLoader(
            ds, batch_size=self.batch_size, num_workers=num_workers,
            pin_memory=True, drop_last=True, worker_init_fn=worker_init_fn)

    def train_dataloader(self):
        return self._make(self.train_data_list, self.train_image_transform, self.num_workers)

    def val_dataloader(self):
        return self._make(self.val_data_list, self.val_image_transform, self.val_num_workers)
