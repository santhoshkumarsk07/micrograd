"""
Simple example demonstrating micrograd's autograd capabilities
This shows how gradients are automatically calculated!
"""

import sys
sys.path.insert(0, '/home/claude/micrograd')

from micrograd.engine import Value

print("=" * 50)
print("MICROGRAD - Simple Autograd Example")
print("=" * 50)

# Create some values
a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)

# Build a computation graph
e = a * b
d = e + c
f = Value(-2.0)
L = d * f

print(f"\nForward pass:")
print(f"a = {a.data}")
print(f"b = {b.data}")
print(f"c = {c.data}")
print(f"e = a * b = {e.data}")
print(f"d = e + c = {d.data}")
print(f"f = {f.data}")
print(f"L = d * f = {L.data}")

# Perform backpropagation
L.backward()

print(f"\nBackward pass (gradients):")
print(f"dL/da = {a.grad}")
print(f"dL/db = {b.grad}")
print(f"dL/dc = {c.grad}")
print(f"dL/de = {e.grad}")
print(f"dL/dd = {d.grad}")
print(f"dL/df = {f.grad}")
print(f"dL/dL = {L.grad}")

print("\n" + "=" * 50)
print("Neural Network Example")
print("=" * 50)

from micrograd.nn import MLP

# Create a simple neural network
# Input: 3 features, Hidden layers: [4, 4], Output: 1
model = MLP(3, [4, 4, 1])

print(f"\nModel parameters: {len(model.parameters())} total")

# Example input
x = [Value(2.0), Value(3.0), Value(-1.0)]
output = model(x)

print(f"\nInput: {[xi.data for xi in x]}")
print(f"Output: {output.data}")

# Backward pass
output.backward()
print(f"\nGradient w.r.t. first parameter: {model.parameters()[0].grad}")

print("\n✅ Example complete! The autograd engine works!")
