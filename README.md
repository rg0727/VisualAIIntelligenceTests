# VisualAIIntelligenceTests
Naive knowledge-based AI agents that mimic human visual computation to solve historically human intelligence tests (Raven's Progressive Matrices, MENSA). 

# Raven's Progressive Matrices Solver (C++)

This agent naively solves Raven's Progressive Matrices, a human visual intelligence test that AI has historically failed to pass with 100% accuracy. This naive solver OpenCV to classify the transformation and logical progression of two images using the difference in their Dark Pixel Ratio (DPR) and Intensity to Pixel Ratio (IPR) in C++. 

"Raven's Progressive Matrices (often referred to simply as Raven's Matrices) or RPM is a non-verbal test typically used to measure general human intelligence and abstract reasoning and is regarded as a non-verbal estimate of fluid intelligence." https://en.wikipedia.org/wiki/Raven%27s_Progressive_Matrices

Given that Raven’s Intelligence Problems are defined by a series of transformations from row-to-row or column-to-column, the set of challenges posed by Raven's test often boils down to detecting the pattern in pixel transformations from analogous rows/columns and creating an threshold expectation for an answer. If we assume that there is a 50/50 chance an agent is solving a horizontal or vertical problem, this agent usings naive pixel intensity knowledge to solve these problems through calculating a succession of linear equations and their expected changes in IPR and DPR.
