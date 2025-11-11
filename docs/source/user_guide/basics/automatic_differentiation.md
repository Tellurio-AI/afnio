# Automatic Differentiation

When training AI agents and workflows, the most commonly used optimization algorithm is **back propagation**, where parameters such as prompts—or even specific sections of a prompt—are adjusted based on the gradient of the loss function with respect to the given parameter.

In Afnio, a **gradient** is not just a numeric value—it is semantic feedback: a meaningful suggestion, correction, or improvement for a prompt or template. Gradients in Afnio represent how your agent’s language or logic should be updated to better achieve the desired outcome, based on feedback from evaluators, users, or other modules.

To compute those gradients, Afnio has a built-in differentiation engine
called [`afnio.autodiff`](../../generated/afnio.autodiff). It supports automatic computation of gradient for any computational graph.

---
