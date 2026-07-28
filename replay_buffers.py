import torch
from torchrl.data import LazyTensorStorage, PrioritizedReplayBuffer


class PrioritizedReplayBufferWrapper:
    def __init__(self, alpha: float, beta_start: float, beta_end: float, max_buffer_capacity, batch_size):
        self.replay_buffer = PrioritizedReplayBuffer(
            alpha = alpha, 
            beta = beta_start,
            storage=LazyTensorStorage(max_size = max_buffer_capacity),
            batch_size = batch_size
        )

        self.beta_start = beta_start
        self.beta_end = beta_end
        if self.beta_end is not None:
            self.use_beta_annealing = True
        else:
            self.use_beta_annealing = False


    def extend(self, data):
        self.replay_buffer.extend(data)


    def update_priority(self, loss_tensor, sample_indices, eps = 1e-6):

        # proportional priority
        priority = loss_tensor + eps

        # clip priority
        priority = torch.clamp(priority, max=1.0)

        self.replay_buffer.update_priority(index = sample_indices, priority = priority)


    def update_beta(self, current_step, total_step):
        if not self.use_beta_annealing:
            return
        else:
            # linear annealing beta 
            progress = min(current_step / total_step, 1.0)
            current_beta = self.beta_start + (self.beta_end - self.beta_start) * progress
            self.replay_buffer.sampler._beta = current_beta


    def sample(self, batch_size):
        model_input, info = self.replay_buffer.sample(batch_size, return_info=True)
        return model_input, info

    def __len__(self):
        return len(self.replay_buffer)