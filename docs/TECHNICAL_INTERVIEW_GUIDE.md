# Technical interview guide
**How do you defend the evaluation?** The unit of prediction is a recording. Machine IDs are assigned before windowing, exact decoded duplicates are rejected and only training statistics are fitted. One held-out ID and archive-prefix sampling are weak evidence of generalization. Next, pre-register rotating outer test IDs with inner validation and broader data.

**Why train on labeled development clips?** The objective here is a supervised engineering baseline. It is not comparable with the normal-only DCASE benchmark. Report this distinction with every number.

**What did you learn from errors?** Epoch 1 minimized validation loss despite subsequent training improvements. Eight normal files triggered and five anomalous files were missed on ID 06. Machine-dependent features and weak window labels deserve separate experiments.

**How does GCC-PHAT work?** Normalize the cross spectrum to retain phase, inverse-transform and search for the delay within ±d/c. Invert the far-field delay with arcsin. A microphone swap reverses the sign. Two microphones alone cannot determine front versus back or range.

**Why keep the FP32 graph?** In one local measurement it had lower P95 and closer logits than QDQ. Benchmark on the target device with feature extraction before choosing a deployment format.

**What does the pose rule know?** Only image-plane geometry from provided points. Head distance is normalized by projected segment length, which helps under uniform scaling but does not solve perspective or camera motion.
