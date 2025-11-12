# Automatic Differentiation

<!-- Document Variable.retain_grad() -->
<!-- Document Variable.detach() -->

When training AI agents and workflows, the most commonly used optimization algorithm is **back propagation**, where parameters such as prompts—or even specific sections of a prompt—are adjusted based on the gradient of the loss function with respect to the given parameter.

In Afnio, a **gradient** is not just a numeric value—it is semantic feedback: a meaningful suggestion, correction, or improvement for a prompt or template. Gradients in Afnio represent how your agent’s language or logic should be updated to better achieve the desired outcome, based on feedback from evaluators, users, or other modules.

To compute those gradients, Afnio has a built-in differentiation engine
called [`afnio.autodiff`](../../generated/afnio.autodiff). It supports automatic computation of gradient for any computational graph.

---

## Variables, Functions, and the Computational Graph

Afnio builds a **computational graph** from your operations on [Variables](variables). Each Variable can represent a prompt (or part of a prompt), input, or output in your workflow. When you perform operations (such as addition, splitting, or calling a language model), Afnio tracks these steps and enables gradients to flow back through the graph.

Consider a simple retrieval-augmented agent, with three context inputs (`c1`, `c2`, and `c3`), a user query (`user_query`), two learnable prompts (`system_prompt` and `user_prompt`), and a ground truth answer (`ground_truth`) for evaluation with some loss. It can be defined in Afnio as follows:

**Example:**

```python
import afnio.cognitive.functional as F
from afnio import Variable
from afnio.models.openai import AsyncOpenAI

# Context Variables and user query (not optimized)
c1 = Variable(
    "Customer preferences: likes modern design, hates clutter.", role="context"
)
c2 = Variable(
    "Product info: the AURA lamp has 3 brightness levels and charges via USB type C.",
    role="context",
)
c3 = Variable(
    "Customer chat history: user asked about ambient lighting last time.",
    role="context",
)
user_query = Variable(
    "\n\nWhat type of charging port does the AURA lamp use?", role="user query"
)

# Ground truth for evaluation
ground_truth = Variable("USB-C", role="ground truth")

# Learnable Variables
system_prompt = Variable(
    "You are an expert e-commerce assistant.",
    role="system prompt",
    requires_grad=True,
)
user_prompt = Variable(
    "\n\nAnswer the user's query with a single word.\n\nUser Query: {query}",
    role="user prompt",
    requires_grad=True,
)

# Compose user message and run LM
user_message = F.sum([c1, c2, c3]) + user_prompt
messages = [
    {"role": "system", "content": [system_prompt]},
    {"role": "user", "content": [user_message]},
]
response = F.chat_completion(
    AsyncOpenAI(), messages, inputs={"query": user_query}, model="gpt-4.1-nano"
)

# Evaluate output against ground truth (score, explanation can be used as a loss)
score, explanation = F.exact_match_evaluator(response, ground_truth)
```

This code defines the following **computational graph**:

![Computational Graph](../../_static/img/computational_graph.svg)

In this agent, `system_prompt` and `user_prompt` are parameters that should be optimized. To enable gradient-based optimization, we need to compute the gradients of the loss function with respect to these variables. This is accomplished by setting the `requires_grad` property on each variable.

```{note}
You can set the value of `requires_grad` when creating a variabel, or later by using `x.requires_grad_(True)` method.
```

Any function applied to Variables to build the computational graph is represented by an instance of the [`Function`](../../generated/afnio.autodiff.function) class. This object defines both how to compute the function in the _forward_ pass and how to compute its gradients during _backward propagation_. The reference to the backward propagation function is stored in the `grad_fn` attribute of each Variable.

```python
print(f"Gradient function for user_message: {user_message.grad_fn}")
print(f"Gradient function for response: {response.grad_fn}")
print(f"Gradient function for explanation: {explanation.grad_fn}")
```

_Output:_

```output
Gradient function for user_message: <AddBackward object at 0x7ac0d2383c70>
Gradient function for response: <ChatCompletionBackward object at 0x7ac0d2383ee0>
Gradient function for explanation: <ExactMatchEvaluatorBackward object at 0x7ac0d2383c40>
```

---

## Computing Gradients

To optimize your agent’s parameters (`system_prompt` and `user_prompt`), you need to compute the gradients of your loss function with respect to those Variables. In Afnio, a "gradient" is semantic feedback—such as a suggestion, correction, or improvement—rather than just a numeric value. Gradients are computed by calling `explanation.backward()`, which propagates feedback through the computational graph. You can then access the results in `system_prompt.grad` and `user_prompt.grad`.

Afnio uses language models to generate semantic feedback during backpropagation. Before calling `backward()`, you must specify which model to use for generating these gradients by calling `set_backward_model_client`. This function sets the backend model (such as OpenAI GPT-4.1) that will interpret the explanation and produce meaningful updates for your Variables.

**Example:**

```python
import afnio

afnio.set_backward_model_client(
    "openai/gpt-4.1",
    completion_args={"temperature": 1.0, "max_completion_tokens": 32000},
)
explanation.backward()
print(system_prompt.grad)
print(user_prompt.grad)
```

_Output:_

```output
[Variable(data=Consider making the system prompt more explicit about the need for exact and fully specified answers rather than just expertise. For exact-match objectives, clarify that the assistant must produce literal and complete responses as found in the product information, avoiding generalizations or abbreviations., role=feedback to system prompt, requires_grad=False)]
[Variable(data=Here is the combined feedback we got for this specific user prompt and other variables: Revise the instruction to explicitly require the model to copy the target response verbatim from the information provided, emphasizing exact string match when answering user queries. Avoid phrases like 'single word' unless also clarifying the need for precise wording and formatting (for instance, matching hyphens or suffixes present in the correct answer)., role=feedback to user prompt, requires_grad=False)]
```

```{note}
We run `backward()` on `explanation` rather than `score` because the `score` is a numeric value (such as accuracy or similarity) and does not contain actionable feedback for prompt improvement. The `explanation`, however, is a structured, language-based suggestion or critique that can be interpreted by a language model to generate semantic gradients. Running `backward()` on the `explanation` ensures that the feedback is meaningful and relevant for updating prompts or logic in your agent.
```

```{note}
- We can only obtain the `grad` properties for the leaf nodes of the computational graph, which have `requires_grad` property set to `True`. For all other nodes in our graph, gradients will not be available.
- By default, you can only call `backward()` once per computational graph for performance reasons. If you need to perform multiple backward passes on the same graph (such as for multi-task training), use `retain_graph=True` in your `backward()` call.
```
