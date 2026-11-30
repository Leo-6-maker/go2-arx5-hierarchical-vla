"""Pinned OmniVGGT targets from actually present views only.

Prequalification implementation choice: remove absent views from teacher
attention, then restore their masked token slots. This differs from upstream
white dummy views and must be recorded in all three matched V9 contracts.
No persistent teacher-feature cache or student-prefix cache is introduced.
"""
import dataclasses
import re
import numpy as np

def make_visible_only_shard(config,*,device_id,state_dict):
    import torch
    from openpi.training.align_utils import _TorchAlignFeatureShard
    class VisibleOnlyShard(_TorchAlignFeatureShard):
        def _load_model(self,state):
            from omnivggt.models.omnivggt import OmniVGGT
            model=OmniVGGT(enable_camera=False,enable_point=False,enable_depth=False)
            missing,unexpected=model.load_state_dict(state,strict=False)
            if missing or any(not re.match(r'^(camera_head|point_head|depth_head|track_head)\.',key)for key in unexpected):
                raise ValueError('Teacher trunk checkpoint mismatch: '+repr((missing,unexpected)))
            self.load_receipt=dict(missing_keys=list(missing),unused_disabled_heads=list(unexpected))
            model.requires_grad_(False);return model

        @torch.inference_mode()
        def _extract_features(self,observation,reference_tokens):
            names=list(observation.images);tokens_per_view=reference_tokens//len(names)
            if reference_tokens%len(names):raise ValueError('Fixed per-view image-token grid')
            valid=[]
            for key in names:
                mask=np.asarray(observation.image_masks[key],bool)
                if mask.all():valid.append(key)
                elif mask.any():raise ValueError('One native protocol chunk must have uniform actual camera availability')
            if not valid:raise ValueError('No observed view; never manufacture a teacher target')
            reduced=dataclasses.replace(observation,images={k:observation.images[k]for k in valid},
                image_masks={k:observation.image_masks[k]for k in valid},
                image_padding_mask={k:observation.image_padding_mask[k]for k in valid})
            targets,mask=super()._extract_features(reduced,len(valid)*tokens_per_view)
            if targets.ndim!=3:raise ValueError('Pinned last-layer non-adaptive teacher contract')
            whole=torch.zeros((targets.shape[0],reference_tokens,targets.shape[-1]),device=targets.device,dtype=targets.dtype)
            whole_mask=torch.zeros((mask.shape[0],reference_tokens),device=mask.device,dtype=torch.bool)
            for j,key in enumerate(valid):
                position=names.index(key);whole[:,position*tokens_per_view:(position+1)*tokens_per_view]=targets[:,j*tokens_per_view:(j+1)*tokens_per_view]
                whole_mask[:,position*tokens_per_view:(position+1)*tokens_per_view]=mask[:,j*tokens_per_view:(j+1)*tokens_per_view]
            return whole.contiguous().detach(),whole_mask.contiguous().detach()
    if config.use_camera_params or config.vggt_adapt_layers_align or config.vggt_layers_align!=-1:
        raise ValueError('Do not change the first V9 teacher/configuration')
    return VisibleOnlyShard(config,device_id=device_id,state_dict=state_dict)
