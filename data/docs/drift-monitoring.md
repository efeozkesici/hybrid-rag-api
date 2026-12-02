# Monitoring drift in production ML and LLM systems

Models degrade silently when the data they see in production moves away from the training data. For tabular features, track the Population Stability Index (PSI) per feature on a daily window. A PSI below 0.1 is usually stable, 0.1 to 0.25 deserves a look, and a PSI above 0.25 indicates a major shift that should trigger an alert and often a retraining review. The two-sample Kolmogorov-Smirnov test is a useful complement for continuous features.

For LLM features, there is no single feature distribution, so monitor proxies: input length, language mix, refusal rate, schema-validation failure rate and the score of an LLM-as-a-judge on a sampled slice of traffic. Version every prompt, and log the prompt version with each request so a regression can be traced to a change.

Alert on rates, not single events. A rolling window with a threshold and a minimum sample size avoids noisy pages at night when traffic is low.
