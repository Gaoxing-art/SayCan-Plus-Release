# IntentVideo paper results

**SayCan+ reaches 35.61% macro mIoU** on the paper’s Separate protocol, which requests one availability state at a time. The evaluation covers 1,040 queries from 208 test videos. All 1,151 positive query–state slots remain in the denominator, including 34 with no valid evidence in the sampled history. Macro mIoU weights the three states equally. Micro mIoU averages over slots. [Main paper, Section 5.1](../papers/SayCan-Plus.pdf)

## Main paper results

Table 3 compares staged training on the same backbone. The main augmentation configuration uses Human State-Verify. Scores are percentages. Gains in percentage points were computed before rounding.

| System | Ready mIoU | Actionable mIoU | Infeasible mIoU | Micro mIoU | Macro mIoU | Macro gain over Base SFT |
|---|---:|---:|---:|---:|---:|---:|
| Base SFT | 34.26 | 28.68 | 32.07 | 32.46 | 31.67 | — |
| SFT + augmentation | 36.26 | 33.15 | 35.21 | 35.29 | 34.87 | +3.21 pp |
| SayCan+ | 37.00 | 35.60 | 34.24 | 36.19 | **35.61** | **+3.95 pp** |

With identical frame predictions, augmentation improved macro mIoU by 2.36 points using Base SFT frames and by 2.74 points using augmented SFT frames (Table 4). With the augmented spatial adapter fixed, standard GRPO reached 34.41% macro mIoU and ReFiD-GRPO reached 35.61%. Relative to augmented SFT, ReFiD-GRPO increased valid frame selection (FrameHit) from 69.68% to 72.20%. These are single-run training comparisons. [Main paper, Tables 3–5](../papers/SayCan-Plus.pdf)

## Supplementary Table S3

The supplement compares alternative reviewers at State-Verify. All variants use the same candidate evidence before verification and the same downstream editing and review procedure. Each variant produces its own accepted images, so the scores reflect differences in both the retained data and the verifier’s decisions. [Supplement, Section C.1 and Table S3](../papers/520.pdf)

| State-Verify | Matched SFT macro mIoU (%) | SFT + ReFiD-GRPO macro mIoU (%) |
|---|---:|---:|
| Human | 34.87 | 35.61 |
| Gemini-4-Argon | 32.29 | — |
| Claude Opus 5.5 | 33.13 | 33.25 |
| Kimi-K3 | 31.91 | — |

A dash marks an unreported refinement result.
