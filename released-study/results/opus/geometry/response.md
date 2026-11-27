```json
{
  "width": 26,
  "height": 19,
  "objects": [
    {"id": "01", "class": "tile", "box": [23, 2, 25, 4]},
    {"id": "02", "class": "bar", "box": [9, 4, 21, 12]},
    {"id": "03", "class": "tile", "box": [3, 12, 7, 16]},
    {"id": "04", "class": "strip", "box": [7, 2, 19, 4]}
  ]
}
```

How each step changes the numbers:
1. **Resize ×2:** every coordinate doubles, and the canvas becomes 22×14.
2. **Padding:** add 1 to each x and 2 to each y. The canvas becomes 22+1+3 = 26 wide and 14+2+3 = 19 high.
3. **Horizontal flip:** the new left is 26 − old right, and the new right is 26 − old left. The y values don't change.

Box `04` lands back on the same coordinates after the flip because it sits in the middle of the canvas.
