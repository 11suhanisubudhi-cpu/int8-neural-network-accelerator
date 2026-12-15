
from PIL import Image, ImageDraw, ImageFont

# Create a black 280 x 280 image.
image = Image.new("L", (280, 280), 0)

draw = ImageDraw.Draw(image)

# Draw a handwritten-style digit 7.
draw.line(
    [(65, 65), (215, 65), (105, 220)],
    fill=255,
    width=18
)

# Slightly soften the strokes.
image = image.resize((28, 28), Image.Resampling.LANCZOS)
image = image.resize((280, 280), Image.Resampling.NEAREST)

image.save("test_digit_7.png")

print("Test digit image created successfully!")
