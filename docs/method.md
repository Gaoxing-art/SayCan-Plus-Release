# SayCan+ method

SayCan+ connects two decisions in state-aware visual intention grounding. The temporal adapter selects an observation that still shows the requested state. The spatial adapter identifies a qualifying object and returns its bounding box in that frame. Both use Qwen3-VL-8B-Thinking with LoRA. [Main paper, Sections 4 and 5.1](../papers/SayCan-Plus.pdf)

## Learn to distinguish availability in one scene

Start with a real training image containing a Ready object. Match a donor of the same object category by scene and requested state. The donor must be Actionable or Infeasible for the target intention. After reason and foreground screening, a human reviewer judges whether the donor evidence supports that state under the target intention. The main configuration makes fresh API calls for candidate screening, placement and visual review. Each run builds its own review queue and accepted training examples. [Human State-Verify and augmentation](fresh_augmentation.md)

FLUX inserts the verified donor while preserving the original Ready target and the visible cues to the donor’s state. Visual review accepts the edit, requests a repair or rejects it. Each accepted image supplies two targets for the same intention. Asking for Ready selects the original object, while asking for the donor’s state selects the inserted instance. The spatial adapter learns to name and localize each target using supervised fine-tuning on original and accepted training images.

## Learn to select evidence from real video

Initialize the temporal adapter from the trained spatial checkpoint and keep a fixed copy of the spatial adapter for grounding. First supervise frame selection on the original video windows. Then apply repair-guided Frame-ID GRPO (ReFiD-GRPO). A prediction earns a reward of one when its frame is among the supplied observations with valid ground-truth boxes for that intention and state.

For a well-formed but incorrect selection, temporarily remove that frame and let the same policy try again. Keep a correction only if ground truth verifies the newly selected frame. Deduplicate successful alternatives for each window and train on their answer tokens using the **complete original history**, including the original distractor. The paper adds this repair loss to the original GRPO objective with coefficient 0.02. The original group rewards and advantages are computed from the original rollouts. [Main paper, Section 4.2.2 and Figure 5](../papers/SayCan-Plus.pdf)

## Inference and scoring

Given the intention, the requested state and up to 32 uniformly sampled frames from the preceding 135 seconds, the temporal adapter selects one supplied frame. The spatial adapter predicts an object name and uses it to localize an instance in that frame. The frame ID and box form the scored prediction.

For a valid frame, the evaluator takes the best IoU against qualifying boxes in that frame. Invalid predictions and positive slots without valid sampled evidence score zero. Macro mIoU averages the three state-wise means. [Evaluation protocol and paper results](historical_results.md)
