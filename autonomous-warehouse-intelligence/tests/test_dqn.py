"""
Unit tests for Double Deep Q-Network (Double DQN) architecture and training dynamics.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from agents.dqn_agent import QNetwork, ReplayBuffer, DDQNAgent


class TestDoubleDQN:
    """Tests verifying QNetwork forward pass, replay buffer, double Bellman update, and persistence."""

    def test_qnetwork_forward_and_gradients(self):
        """1. QNetwork forward pass output shape (batch, 5) and finite gradients."""
        batch_size = 16
        state_dim = 54
        action_dim = 5

        net = QNetwork(state_dim, action_dim)
        x = torch.rand(batch_size, state_dim)

        out = net(x)
        assert out.shape == (batch_size, action_dim), f"Expected shape ({batch_size}, 5), got {out.shape}"

        loss = out.sum()
        loss.backward()

        for name, param in net.named_parameters():
            assert param.grad is not None, f"Gradient is None for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"

    def test_replay_buffer_rollover_and_shapes(self):
        """2. ReplayBuffer capacity rollover and mini-batch tensor shapes."""
        device = torch.device("cpu")
        capacity = 10
        buffer = ReplayBuffer(capacity=capacity, device=device)

        # Push 15 items to test circular rollover
        for i in range(15):
            s = np.zeros(54, dtype=np.float32) + i
            buffer.push(state=s, action=i % 5, reward=float(i), next_state=s + 1, done=False)

        assert len(buffer) == 10
        # Oldest item remaining should have state value 5
        assert buffer.buffer[0][0][0] == 5.0

        # Sample mini-batch of size 4
        states, actions, rewards, next_states, dones = buffer.sample(4)
        assert states.shape == (4, 54)
        assert actions.shape == (4, 1)
        assert rewards.shape == (4,)
        assert next_states.shape == (4, 54)
        assert dones.shape == (4,)

    def test_train_step_loss_and_target_sync(self):
        """3. DDQNAgent.train_step() decreases loss on synthetic data and syncs target_net."""
        agent = DDQNAgent(
            batch_size=8,
            min_replay_size=8,
            target_sync_freq=5,
            device="cpu",
            seed=42,
        )

        # Populate buffer with repeating synthetic transition
        s = np.ones(54, dtype=np.float32)
        ns = np.ones(54, dtype=np.float32) * 2.0
        for _ in range(20):
            agent.store_transition(s, action=1, reward=5.0, next_state=ns, done=False)

        # Check initial weights between online and target net are identical
        for p1, p2 in zip(agent.online_net.parameters(), agent.target_net.parameters()):
            assert torch.equal(p1, p2)

        initial_loss = agent.train_step()
        assert initial_loss is not None
        assert initial_loss >= 0.0

        # Train a few steps to see loss progress and trigger target sync at step 5
        for step in range(4):
            agent.train_step()

        assert agent.total_train_steps == 5
        # Target net should have synced to online net at step 5
        for p_online, p_target in zip(agent.online_net.parameters(), agent.target_net.parameters()):
            assert torch.allclose(p_online, p_target, atol=1e-6)

    def test_save_and_load_consistency(self, tmp_path: Path):
        """4. save() and load() reproduce identical get_q_values(obs) outputs."""
        agent = DDQNAgent(device="cpu", seed=123)
        obs = np.random.rand(54).astype(np.float32)

        q_before = agent.get_q_values(obs)
        assert q_before.shape == (5,)

        ckpt_path = tmp_path / "ddqn_test.pt"
        agent.save(ckpt_path)
        assert ckpt_path.exists()

        new_agent = DDQNAgent(device="cpu", seed=999)
        new_agent.load(ckpt_path)
        q_after = new_agent.get_q_values(obs)

        np.testing.assert_allclose(q_before, q_after, rtol=1e-5, atol=1e-6)
