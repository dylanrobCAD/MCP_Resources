from dataclasses import dataclass
from typing import List

@dataclass
class Container:
    x: float
    y: float
    z: float
    dx: float = 6.0  # Length
    dy: float = 2.5  # Width
    dz: float = 2.6  # Height
    color: str = "#3498db" # Default blue

def generate_layout(building_type: str) -> List[Container]:
    containers = []

    # Standard dimensions
    L = 6.0
    W = 2.5
    H = 2.6

    bt = building_type.lower().strip()

    if bt == "studio":
        # One container
        containers.append(Container(0, 0, 0))

    elif bt == "1bed":
        # Two containers side-by-side
        containers.append(Container(0, 0, 0))
        containers.append(Container(0, W, 0))

    elif bt == "2bed":
        # Three containers (e.g., L-shape or 3 wide)
        # Let's do 2 side-by-side, and one forming an L at the end
        containers.append(Container(0, 0, 0))
        containers.append(Container(0, W, 0))
        # Third one perpendicular? Or just linear?
        # Linearity is safer for "basic" modular.
        containers.append(Container(0, W*2, 0))

    else:
        # Default to studio if unknown
        containers.append(Container(0, 0, 0))

    return containers
