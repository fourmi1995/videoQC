"""P6-3 mini GRPO 的纯逻辑单测（不加载 SDXL / CLIP）。"""

from __future__ import annotations

import math
import unittest

from scripts.train_image_grpo import (
    _as_tensor,
    aesthetic_reward,
    group_advantages,
    kl_penalty,
    normalize_rewards,
    ppo_clip_loss,
)


class TestGroupAdvantages(unittest.TestCase):
    def test_mean_zero_and_unit_scale(self) -> None:
        advs = group_advantages([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(sum(advs), 0.0, places=6)
        std = math.sqrt(sum(a * a for a in advs) / len(advs))
        self.assertAlmostEqual(std, 1.0, places=4)

    def test_identical_rewards_give_zero(self) -> None:
        self.assertEqual(group_advantages([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0])

    def test_best_gets_positive_worst_negative(self) -> None:
        advs = group_advantages([0.1, 0.9, 0.5])
        self.assertGreater(advs[1], 0)
        self.assertLess(advs[0], 0)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            group_advantages([])

    def test_single_element_is_zero(self) -> None:
        self.assertEqual(group_advantages([3.0]), [0.0])


class TestKlPenalty(unittest.TestCase):
    def test_identical_is_zero(self) -> None:
        self.assertEqual(kl_penalty([-1.0, -2.0], [-1.0, -2.0]), 0.0)

    def test_positive_when_new_higher(self) -> None:
        self.assertGreater(kl_penalty([-1.0], [-2.0]), 0)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            kl_penalty([-1.0], [-1.0, -2.0])

    def test_empty_returns_zero(self) -> None:
        self.assertEqual(kl_penalty([], []), 0.0)


class TestPpoClipLoss(unittest.TestCase):
    def test_no_change_zero_advantage_gives_zero_loss(self) -> None:
        loss, frac = ppo_clip_loss([-1.0, -2.0], [-1.0, -2.0], [0.0, 0.0])
        self.assertAlmostEqual(loss, 0.0, places=6)
        self.assertEqual(frac, 0.0)

    def test_positive_advantage_lowers_loss_when_ratio_up(self) -> None:
        # ratio > 1 且优势为正 → loss 变负（鼓励）
        loss_up, _ = ppo_clip_loss([-0.5], [-1.0], [1.0])
        loss_same, _ = ppo_clip_loss([-1.0], [-1.0], [1.0])
        self.assertLess(loss_up, loss_same)

    def test_clipping_activates_beyond_eps(self) -> None:
        # ratio = e^1 ≈ 2.72，远超 1.2 → 应被裁剪
        _, frac = ppo_clip_loss([0.0], [-1.0], [1.0], clip_eps=0.2)
        self.assertEqual(frac, 1.0)

    def test_no_clip_within_eps(self) -> None:
        # ratio = e^0.01 ≈ 1.01 < 1.2 → 不裁剪
        _, frac = ppo_clip_loss([-0.99], [-1.0], [1.0], clip_eps=0.2)
        self.assertEqual(frac, 0.0)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            ppo_clip_loss([-1.0], [-1.0, -2.0], [1.0])

    def test_empty_returns_zero(self) -> None:
        self.assertEqual(ppo_clip_loss([], [], []), (0.0, 0.0))


class TestNormalizeRewards(unittest.TestCase):
    def test_group_mode_standardizes(self) -> None:
        out = normalize_rewards([1.0, 2.0, 3.0], "group")
        self.assertAlmostEqual(sum(out), 0.0, places=6)

    def test_raw_mode_passthrough(self) -> None:
        self.assertEqual(normalize_rewards([0.3, 0.7], "raw"), [0.3, 0.7])


class TestAestheticReward(unittest.TestCase):
    def _img(self, fill: int, pattern: str = "flat"):
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (128, 128), (fill, fill, fill))
        if pattern == "checker":
            d = ImageDraw.Draw(img)
            for y in range(0, 128, 8):
                for x in range(0, 128, 8):
                    if (x // 8 + y // 8) % 2 == 0:
                        d.rectangle([x, y, x + 7, y + 7], fill=(20, 20, 20))
        return img

    def test_output_range_and_count(self) -> None:
        imgs = [self._img(128), self._img(0), self._img(255)]
        out = aesthetic_reward(imgs)
        self.assertEqual(len(out), 3)
        for v in out:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    def test_mid_gray_beats_black_and_white_on_exposure(self) -> None:
        # 曝光项：128 最接近理想；纯黑/纯白曝光项为 0
        out = aesthetic_reward([self._img(128), self._img(0)])
        self.assertGreater(out[0], out[1])

    def test_textured_beats_flat_on_sharpness(self) -> None:
        flat = self._img(128, "flat")
        checker = self._img(128, "checker")
        out = aesthetic_reward([flat, checker])
        self.assertGreater(out[1], out[0])


class TestAsTensor(unittest.TestCase):
    """CLIP embedding 提取要同时兼容 transformers 4.x（Tensor）与 5.x（ModelOutput）。

    远程环境是 5.27.1，get_image_features 返回 BaseModelOutputWithPooling，
    直接 .norm() 会 AttributeError——这是实跑第 1 步就崩的原因。
    """

    class _FakeOutput:
        def __init__(self, **kw) -> None:
            self.__dict__.update(kw)

    class _FakeTensor:
        """最小 Tensor 替身：只提供 norm / dim / __getitem__。"""

        def __init__(self, shape, tag="t") -> None:
            self.shape = shape
            self.tag = tag

        def dim(self) -> int:
            return len(self.shape)

        def __getitem__(self, idx):
            return self

        def norm(self, *a, **kw):
            return self

    def test_passthrough_tensor_4x(self) -> None:
        t = self._FakeTensor((4, 512))
        self.assertIs(_as_tensor(t), t)

    def test_extract_pooler_output_5x(self) -> None:
        t = self._FakeTensor((4, 512))
        out = self._FakeOutput(pooler_output=t, last_hidden_state=self._FakeTensor((4, 8, 512)))
        self.assertIs(_as_tensor(out), t)

    def test_extract_image_embeds_when_no_pooler(self) -> None:
        t = self._FakeTensor((4, 512))
        out = self._FakeOutput(image_embeds=t)
        self.assertIs(_as_tensor(out), t)

    def test_fallback_to_last_hidden_state_takes_cls_token(self) -> None:
        t = self._FakeTensor((4, 8, 512))
        out = self._FakeOutput(last_hidden_state=t)
        self.assertIs(_as_tensor(out), t)  # 3 维时取 [:, 0]

    def test_raises_on_unknown_output(self) -> None:
        with self.assertRaises(TypeError):
            _as_tensor(self._FakeOutput(foo=1))


if __name__ == "__main__":
    unittest.main()