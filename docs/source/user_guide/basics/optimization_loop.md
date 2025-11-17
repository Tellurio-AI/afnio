# Optimization Loop

Training an AI agent or workflow is an iterative process: in each iteration, the agent makes a guess about the output, calculates the error in its guess (loss), collects feedback with respect to its parameters (see [Automatic Differentiation](automatic_differentiation)), and optimizes these parameters to improve future predictions. In Afnio, this means iteratively refining parameters—such as prompts, templates, or logic—based on feedback from evaluators or loss functions to better achieve your desired outcomes.

A typical optimization loop in Afnio consists of:

- **Forward Pass:** The agent or workflow processes input data and generates outputs.
- **Evaluation:** Outputs are compared to ground truth or assessed by evaluators, producing scores and semantic feedback (gradients).
- **Backward Pass:** Semantic feedback is backpropagated through the computational graph to accumulate gradients for learnable parameters.
- **Parameter Update:** The optimizer uses accumulated gradients to update parameters, improving the agent’s performance.
