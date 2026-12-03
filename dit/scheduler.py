"""Linear diffusion noise and one-step epsilon-based latent restoration."""

import torch
import torch.nn as nn


class DiffusionScheduler(nn.Module):
    def __init__(
        self,
        num_timesteps=1000,
        schedule="linear",
        beta_start=1.0e-4,
        beta_end=2.0e-2,
    ):
        super().__init__()
        self.num_timesteps = int(num_timesteps)
        self.schedule = str(schedule)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        if self.schedule != "linear":
            raise ValueError("Only the linear schedule is currently supported")
        if not 0.0 < self.beta_start < self.beta_end < 1.0:
            raise ValueError("Require 0 < beta_start < beta_end < 1")
        betas = torch.linspace(
            self.beta_start,
            self.beta_end,
            self.num_timesteps,
            dtype=torch.float32,
        )
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - betas, dim=0))

    def config_dict(self):
        return {
            "num_timesteps": self.num_timesteps,
            "schedule": self.schedule,
            "beta_start": self.beta_start,
            "beta_end": self.beta_end,
        }

    def _extract(self, values, timestep, reference):
        timestep = timestep.to(device=values.device, dtype=torch.long)
        selected = values.gather(0, timestep.clamp(0, self.num_timesteps - 1))
        return selected.to(device=reference.device, dtype=reference.dtype).view(
            -1, *([1] * (reference.ndim - 1))
        )

    def add_noise(self, proposal_state, noise, timestep):
        alpha = self._extract(self.alphas_cumprod, timestep, proposal_state)
        return alpha.sqrt() * proposal_state + (1.0 - alpha).sqrt() * noise

    def restore_from_epsilon(self, noisy_latent, epsilon_prediction, t_diff):
        alpha = self._extract(self.alphas_cumprod, t_diff, noisy_latent)
        return (
            noisy_latent - (1.0 - alpha).sqrt() * epsilon_prediction
        ) / alpha.sqrt()

    def one_step(
        self,
        model,
        image,
        proposal,
        teacher_feature,
        t_add,
        t_diff,
        noise=None,
        noise_scale=1.0,
        generator=None,
        deterministic_latent=True,
    ):
        proposal_latent, proposal_mu, proposal_logvar = model.encode_proposal(
            proposal, deterministic=bool(deterministic_latent)
        )
        image_condition = model.encode_image(image)
        if noise is None:
            noise = torch.randn(
                proposal_latent.shape,
                device=proposal_latent.device,
                dtype=proposal_latent.dtype,
                generator=generator,
            )
        elif noise.shape != proposal_latent.shape:
            raise ValueError(
                f"Expected latent noise {tuple(proposal_latent.shape)}, "
                f"got {tuple(noise.shape)}"
            )
        else:
            noise = noise.to(
                device=proposal_latent.device, dtype=proposal_latent.dtype
            )
        if torch.is_tensor(noise_scale):
            applied_noise_scale = noise_scale.to(
                device=noise.device, dtype=noise.dtype
            )
            if applied_noise_scale.ndim == 0:
                applied_noise_scale = applied_noise_scale.expand(noise.shape[0])
            if (
                applied_noise_scale.ndim != 1
                or applied_noise_scale.shape[0] != noise.shape[0]
            ):
                raise ValueError(
                    "Tensor noise_scale must be scalar or have one value per batch item"
                )
            if torch.any(applied_noise_scale < 0.0):
                raise ValueError("noise_scale must be non-negative")
        else:
            value = float(noise_scale)
            if value < 0.0:
                raise ValueError("noise_scale must be non-negative")
            applied_noise_scale = noise.new_full((noise.shape[0],), value)
        noise = noise * applied_noise_scale.view(
            -1, *([1] * (noise.ndim - 1))
        )
        noisy_proposal = self.add_noise(proposal_latent, noise, t_add)
        epsilon_prediction = model(
            noisy_proposal,
            t_diff,
            image_condition,
            teacher_feature,
        )
        restored_latent = self.restore_from_epsilon(
            noisy_proposal, epsilon_prediction, t_diff
        )
        mask_logit = model.decode_mask(restored_latent)
        output = {
            "mask_logit": mask_logit,
            "epsilon_prediction": epsilon_prediction,
            "restored_latent": restored_latent,
            "injected_noise": noise,
            "noisy_proposal": noisy_proposal,
            "proposal_latent": proposal_latent,
            "proposal_mu": proposal_mu,
            "proposal_logvar": proposal_logvar,
            "image_condition": image_condition,
            "t_add": t_add,
            "t_diff": t_diff,
            "noise_scale": applied_noise_scale,
        }
        return output

    def direct_refine(
        self,
        model,
        image,
        proposal,
        teacher_feature,
        deterministic_latent=True,
    ):
        """Deterministic mask-to-mask counterpart to :meth:`one_step`.

        The DiT, image encoder, proposal encoder, decoder, and SAM3 feature
        injection are unchanged.  Unlike diffusion, the DiT receives a clean
        proposal latent at a fixed zero timestep and its output is decoded
        directly as the refined mask latent.
        """
        proposal_latent, proposal_mu, proposal_logvar = model.encode_proposal(
            proposal, deterministic=bool(deterministic_latent)
        )
        image_condition = model.encode_image(image)
        t_zero = torch.zeros(
            proposal_latent.shape[0],
            device=proposal_latent.device,
            dtype=torch.long,
        )
        refined_latent = model(
            proposal_latent,
            t_zero,
            image_condition,
            teacher_feature,
        )
        return {
            "mask_logit": model.decode_mask(refined_latent),
            "refined_latent": refined_latent,
            "proposal_latent": proposal_latent,
            "proposal_mu": proposal_mu,
            "proposal_logvar": proposal_logvar,
            "image_condition": image_condition,
            "t_diff": t_zero,
        }
