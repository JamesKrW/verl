# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import shutil
import tempfile

import pytest


class TestCheckpointCleanupLogic:
    """Tests for checkpoint cleanup methods in BaseCheckpointManager."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test fixtures."""
        self.test_dir = tempfile.mkdtemp()
        yield
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @pytest.fixture
    def manager(self, monkeypatch):
        """Create a minimal BaseCheckpointManager for testing."""
        import torch.distributed

        monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

        from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager

        class MockModel:
            pass

        class MockOptimizer:
            pass

        return BaseCheckpointManager(
            model=MockModel(),
            optimizer=MockOptimizer(),
            lr_scheduler=None,
            processing_class=None,
            checkpoint_config=None,
        )

    def _create_checkpoint_dir(self, step: int) -> str:
        """Create a mock checkpoint directory."""
        path = os.path.join(self.test_dir, f"global_step_{step}")
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "checkpoint.txt"), "w") as f:
            f.write(f"step={step}")
        return path

    def test_max_ckpt_1_preserves_existing_before_save(self, manager):
        """
        Regression test: max_ckpt_to_keep=1 must NOT delete existing checkpoint before save.
        """
        ckpt_100 = self._create_checkpoint_dir(100)
        manager.previous_saved_paths = [ckpt_100]

        manager.ensure_checkpoint_capacity(max_ckpt_to_keep=1)

        assert os.path.exists(ckpt_100), "Bug: checkpoint deleted before save!"
        assert manager.previous_saved_paths == [ckpt_100]

    def test_max_ckpt_1_deletes_old_after_save(self, manager):
        """After save succeeds, old checkpoint should be deleted."""
        ckpt_100 = self._create_checkpoint_dir(100)
        manager.previous_saved_paths = [ckpt_100]

        ckpt_200 = self._create_checkpoint_dir(200)
        manager.register_checkpoint(ckpt_200, max_ckpt_to_keep=1)

        assert not os.path.exists(ckpt_100)
        assert os.path.exists(ckpt_200)
        assert manager.previous_saved_paths == [ckpt_200]

    def test_max_ckpt_2_keeps_one_before_save(self, manager):
        """With max_ckpt_to_keep=2, pre-save cleanup keeps 1 checkpoint."""
        ckpt_100 = self._create_checkpoint_dir(100)
        ckpt_200 = self._create_checkpoint_dir(200)
        manager.previous_saved_paths = [ckpt_100, ckpt_200]

        manager.ensure_checkpoint_capacity(max_ckpt_to_keep=2)

        assert not os.path.exists(ckpt_100)
        assert os.path.exists(ckpt_200)
        assert len(manager.previous_saved_paths) == 1

    def test_max_ckpt_0_keeps_all(self, manager):
        """max_ckpt_to_keep=0 means unlimited - no deletions."""
        ckpt_100 = self._create_checkpoint_dir(100)
        ckpt_200 = self._create_checkpoint_dir(200)
        manager.previous_saved_paths = [ckpt_100, ckpt_200]

        manager.ensure_checkpoint_capacity(max_ckpt_to_keep=0)
        ckpt_300 = self._create_checkpoint_dir(300)
        manager.register_checkpoint(ckpt_300, max_ckpt_to_keep=0)

        assert os.path.exists(ckpt_100)
        assert os.path.exists(ckpt_200)
        assert os.path.exists(ckpt_300)
        assert len(manager.previous_saved_paths) == 3

    def test_full_save_cycle_max_ckpt_1(self, manager):
        """Simulate multiple save cycles with max_ckpt_to_keep=1."""
        # First save
        manager.ensure_checkpoint_capacity(1)
        ckpt_100 = self._create_checkpoint_dir(100)
        manager.register_checkpoint(ckpt_100, 1)
        assert manager.previous_saved_paths == [ckpt_100]

        # Second save - existing checkpoint must survive pre-save
        manager.ensure_checkpoint_capacity(1)
        assert os.path.exists(ckpt_100), "Bug: checkpoint deleted before save!"

        ckpt_200 = self._create_checkpoint_dir(200)
        manager.register_checkpoint(ckpt_200, 1)
        assert not os.path.exists(ckpt_100)
        assert manager.previous_saved_paths == [ckpt_200]

        # Third save
        manager.ensure_checkpoint_capacity(1)
        assert os.path.exists(ckpt_200), "Bug: checkpoint deleted before save!"

        ckpt_300 = self._create_checkpoint_dir(300)
        manager.register_checkpoint(ckpt_300, 1)
        assert not os.path.exists(ckpt_200)
        assert manager.previous_saved_paths == [ckpt_300]


class TestCheckpointRetentionAcrossResume:
    """Retention must follow the disk, not just what this process saved (trainer layout:
    `<root>/global_step_N/{actor,critic}` + `global_step_N/data.pt`)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.root = tempfile.mkdtemp()
        yield
        shutil.rmtree(self.root, ignore_errors=True)

    @pytest.fixture
    def manager(self, monkeypatch):
        import torch.distributed

        monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
        from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager

        def make():
            return BaseCheckpointManager(model=None, optimizer=None, checkpoint_config=None)

        return make

    def _save(self, mgr, step, role="actor", keep=2):
        """What FSDPCheckpointManager.save_checkpoint does around the actual write."""
        path = os.path.join(self.root, f"global_step_{step}", role)
        mgr.ensure_checkpoint_capacity(keep)
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "model.pt"), "w") as f:
            f.write(str(step))
        mgr.register_checkpoint(path, keep)
        with open(os.path.join(self.root, f"global_step_{step}", "data.pt"), "w") as f:
            f.write("dataloader")
        return path

    def _steps(self, role="actor"):
        return sorted(
            int(n.split("_")[-1])
            for n in os.listdir(self.root)
            if n.startswith("global_step_") and os.path.isdir(os.path.join(self.root, n, role))
        )

    def test_resumed_process_prunes_checkpoints_of_earlier_process(self, manager):
        first = manager()
        for step in (20, 40, 60):
            self._save(first, step)
        assert self._steps() == [40, 60]
        resumed = manager()  # new process, resumes from 60
        for step in (80, 100):
            self._save(resumed, step)
        assert self._steps() == [80, 100], "checkpoints from before the resume were never pruned"

    def test_resume_with_keep_1_prunes_earlier_checkpoint(self, manager):
        self._save(manager(), 100, keep=1)
        self._save(manager(), 120, keep=1)
        assert self._steps() == [120]

    def test_adoption_ignores_later_steps_and_other_roles(self, manager):
        self._save(manager(), 300)  # e.g. a later run's leftover, not ours to delete
        self._save(manager(), 20, role="critic")
        resumed = manager()
        for step in (100, 120, 140):
            self._save(resumed, step)
        assert self._steps() == [120, 140, 300]
        assert self._steps("critic") == [20]

    def test_renamed_away_side_save_does_not_take_a_slot(self, manager):
        """A best-model copy saved to `best_actor.tmp` then renamed must not make the next save delete an extra
        periodic checkpoint (seen: global_step_340 kept its critic but lost its actor)."""
        mgr = manager()
        self._save(mgr, 320)
        self._save(mgr, 340)
        staging = os.path.join(self.root, "best_actor.tmp")
        mgr.ensure_checkpoint_capacity(None)
        os.makedirs(staging)
        mgr.register_checkpoint(staging, None)
        os.replace(staging, os.path.join(self.root, "best_actor"))
        self._save(mgr, 360)
        assert self._steps() == [340, 360]
        assert os.path.isdir(os.path.join(self.root, "best_actor"))

    def test_step_dir_removed_once_all_roles_are_gone(self, manager):
        actor, critic = manager(), manager()
        for step in (20, 40, 60):
            self._save(actor, step, "actor")
            self._save(critic, step, "critic")
        assert sorted(os.listdir(self.root)) == ["global_step_40", "global_step_60"]

    def test_step_dir_kept_while_another_role_remains(self, manager):
        actor = manager()
        self._save(manager(), 20, "critic")
        for step in (20, 40, 60):
            self._save(actor, step, "actor")
        assert sorted(os.listdir(os.path.join(self.root, "global_step_20"))) == ["critic", "data.pt"]

    def test_pre_save_cleanup_never_adopts(self, manager, monkeypatch):
        """Without a path (pre-save cleanup) nothing is adopted, even if cwd looks like a checkpoint dir."""
        self._save(manager(), 20)
        cwd = os.path.join(self.root, "global_step_40", "actor")
        os.makedirs(cwd)
        monkeypatch.chdir(cwd)
        mgr = manager()
        mgr.ensure_checkpoint_capacity(2)
        assert mgr.previous_saved_paths == [] and not mgr._adopted_disk_ckpts
