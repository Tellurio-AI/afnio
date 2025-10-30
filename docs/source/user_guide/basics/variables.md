# Variables

Afnio Variables are the fundamental data structure for representing inputs, outputs,
intermediate values and parameters in an agent or workflow. They can hold strings,
numbers, or lists of these, and support automatic differentiation for optimization and
learning.

Variables are similar to tensors in deep learning frameworks, but are designed for
flexible, language-centric AI workflows. If you’re familiar with PyTorch tensors or
NumPy arrays, you’ll find Afnio Variables intuitive. If not, follow along!

---

## Initializing a Variable

Afnio Variables are always initialized from Python data types: a string, a number, or a list or tuple containing these.

**Examples**

```python
from afnio import Variable

# Scalar string
text = Variable("hello world")

# Scalar number
score = Variable(42)

# List of strings (e.g., inputs, or messages)
inputs = Variable(["I love this!", "Needs improvement.", "All good."])

# List of numbers (e.g., scores)
scores = Variable([1, 2, 3, 4])
```

**Role and Gradient Tracking**

You can assign a semantic `role` to a Variable to describe its purpose in your workflow (e.g., "system prompt", "user query", "feedback"). Setting `requires_grad=True` means the Variable will collect gradients (semantic feedback) during backpropagation, which are then used to improve the Variable—whether it represents the whole prompt or just a part of it—during optimization.

```{note}
In Afnio, a "gradient" is semantic feedback—such as a suggestion to improve a prompt, a correction, or insights about edge cases in your training set—that is backpropagated through your workflow. Unlike deep learning, where gradients are numeric values, Afnio gradients are meaningful language or structured data that guide agent improvement.
```

```python
# Example: system prompt for a sentiment classifier
system_prompt = Variable(
    "You are a helpful assistant. Classify the sentiment of the following message.",
    role="system prompt for sentiment classification",
    requires_grad=True
)
```

Here, if the Variable represents a prompt (or part of a prompt), its `role` helps the [Automatic Differentiation engine](automatic_differentiation) interpret its function, and `requires_grad=True` enables the prompt (or part of a prompt) to be refined automatically during optimization.

---

## Attributes of a Variable

Variables have several useful attributes:

```python
x = Variable(["fruit", "vegetable", "meat"], role="type of food", requires_grad=True)

print(x.data)           # The raw data (string, number, list, or tuple)
print(x.role)           # Semantic role (e.g., "scores", "input sentiment", "classification output")
print(x.requires_grad)  # Whether this variable will collect gradients (feedback) during backpropagation
print(x.grad)           # The gradient (populated after backward; semantic feedback for optimization)
print(x.is_leaf)        # True if this variable was created directly by the user (not by an operation)
print(x.output_nr)      # Output number in the computation graph (advanced usage)
print(x.grad_fn)        # The function that created this variable, if any (None for leaf variables)
```

---

## Operations on Variables

Afnio Variables support arithmetic and string operations, as well as automatic differentiation.

**Addition and concatenation**

_String examples:_

```python
# Scalar string
a = Variable("abc", requires_grad=True)
b = Variable("def")
c = a + b
print(c.data)  # 'abcdef'

# List of strings
x = Variable(["foo", "bar"], requires_grad=True)
y = Variable(["baz", "qux"])
z = x + y
print(z.data)  # ['foobaz', 'barqux']
```

_Number examples:_

```python
# Scalar float
m = Variable(1.5, requires_grad=True)
n = Variable(2.5)
p = m + n
print(p.data)  # 4.0

# List of floats
u = Variable([1.1, 2.2, 3.3], requires_grad=True)
v = Variable([4.4, 5.5, 6.6])
w = u + v
print(w.data)  # [5.5, 7.7, 9.9]
```

**In-place operations**

_Number examples:_

```python
# Scalar number
x = Variable(10)
y = Variable(5)
x += y
print(x.data)  # 15

# List of numbers
a = Variable([1, 2, 3])
b = Variable([4, 5, 6])
a += b
print(a.data)  # [5, 7, 9]
```

_String examples:_

```python
# Scalar string
s = Variable("foo")
t = Variable("bar")
s += t
print(s.data)  # 'foobar'

# List of strings
u = Variable(["foo", "bar"])
v = Variable(["baz", "qux"])
u += v
print(u.data)  # ['foobaz', 'barqux']
```
