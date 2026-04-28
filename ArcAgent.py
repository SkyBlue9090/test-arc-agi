#31d5ba1a - XOR
#195ba7dc  - OR
#c8b7cc0f - Counting pixels inside rectangle
#bbb1b8b6 - Overlay if no overlap, else left only

import numpy as np

from ArcProblem import ArcProblem
from ArcData import ArcData
from ArcSet import ArcSet
from typing import Callable, Any

def get_connected_components(grid):
    visited = set()
    components = []
    rows, cols = grid.shape

    def dfs(r, c, color):
        stack = [(r, c)]
        comp = []

        while stack:
            x, y = stack.pop()
            if (x, y) in visited:
                continue
            if not (0 <= x < rows and 0 <= y < cols):
                continue
            if grid[x, y] != color:
                continue

            visited.add((x, y))
            comp.append((x, y))

            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                stack.append((x+dx, y+dy))

        return comp

    for r in range(rows):
        for c in range(cols):
            if grid[r, c] != 0 and (r, c) not in visited:
                components.append(dfs(r, c, grid[r, c]))

    return components


def find_unique_color(grid):
    values, counts = np.unique(grid, return_counts=True)
    pairs = list(zip(values, counts))
    pairs.sort(key=lambda x: x[1])
    return pairs[0][0]


def project_horizontal(grid, row, color):
    new_grid = grid.copy()
    new_grid[row, :] = color
    return new_grid


def project_vertical(grid, col, color):
    new_grid = grid.copy()
    new_grid[:, col] = color
    return new_grid


def remove_full_row(grid, color):
    return np.array([row for row in grid if not np.all(row == color)])


def crop_to_content(grid):
    rows = np.any(grid != 0, axis=1)
    cols = np.any(grid != 0, axis=0)
    return grid[rows][:, cols]

class Operation:
    def apply(self, grid: np.ndarray) -> np.ndarray:
        raise NotImplementedError()
    
class RotateOp(Operation):
    def __init__(self, k):
        self.k = k

    def apply(self, grid):
        return np.rot90(grid, self.k)


class FlipOp(Operation):
    def __init__(self, axis):
        self.axis = axis  # "h" or "v"

    def apply(self, grid):
        return np.fliplr(grid) if self.axis == "h" else np.flipud(grid)


class ColorMapOp(Operation):
    def __init__(self, mapping):
        self.mapping = mapping

    def apply(self, grid):
        result = grid.copy()
        for k, v in self.mapping.items():
            result[grid == k] = v
        return result


class CropOp(Operation):
    def apply(self, grid):
        return TransformationLibrary.crop_nonzero(grid)


class LargestObjectOp(Operation):
    def apply(self, grid):
        return TransformationLibrary.extract_largest_object(grid)


class FillOp(Operation):
    def __init__(self, color):
        self.color = color

    def apply(self, grid):
        return np.full_like(grid, self.color)

class DiagonalExpandOp(Operation):
    def apply(self, grid):
        result = grid.copy()
        rows, cols = grid.shape

        for r in range(rows):
            for c in range(cols):
                if grid[r, c] != 0:
                    color = grid[r, c]

                    if r+1 < rows and c+1 < cols:
                        result[r+1, c+1] = color
                    if r-1 >= 0 and c-1 >= 0:
                        result[r-1, c-1] = color

        return result

class DiagonalTailOp(Operation):
    """
    Each object is transformed into a diagonal chain.
    """

    def apply(self, grid):
        objects = find_objects(grid)
        if len(objects) == 0:
            return None

        result = grid.copy()
        rows, cols = grid.shape

        for obj in objects:
            color = grid[obj[0][0], obj[0][1]]

            # sort pixels top-left to bottom-right
            obj_sorted = sorted(obj)

            # choose anchor (top-leftmost)
            base_r, base_c = obj_sorted[0]

            # clear original object? NO → keep it

            # project diagonal
            for i in range(len(obj_sorted)):
                r = base_r - i
                c = base_c + i

                if 0 <= r < rows and 0 <= c < cols:
                    if result[r, c] == 0:
                        result[r, c] = color

        return result

class DiagonalConnectOp(Operation):
    """Each object draws a diagonal toward the nearest other object."""
    
    def apply(self, grid):
        objects = find_objects(grid)
        if len(objects) < 2:
            return None

        result = grid.copy()
        rows, cols = grid.shape

        # compute centroids
        centroids = []
        for obj in objects:
            r = sum(r for r, c in obj) / len(obj)
            c = sum(c for r, c in obj) / len(obj)
            centroids.append((r, c))

        for i, obj in enumerate(objects):
            sr, sc = centroids[i]

            # find nearest other object
            best_j = None
            best_dist = float('inf')
            for j, (tr, tc) in enumerate(centroids):
                if i == j:
                    continue
                d = (sr - tr)**2 + (sc - tc)**2
                if d < best_dist:
                    best_dist = d
                    best_j = j

            tr, tc = centroids[best_j]

            # direction toward target
            dr = 1 if tr > sr else -1
            dc = 1 if tc > sc else -1

            color = grid[obj[0][0], obj[0][1]]

            # find edge pixel in that direction
            if dr > 0:
                edge_r = max(r for r, c in obj)
            else:
                edge_r = min(r for r, c in obj)

            if dc > 0:
                edge_c = max(c for r, c in obj)
            else:
                edge_c = min(c for r, c in obj)

            r, c = edge_r + dr, edge_c + dc

            # draw until collision
            while 0 <= r < rows and 0 <= c < cols:
                if result[r, c] != 0:
                    break
                result[r, c] = color
                r += dr
                c += dc

        return result

class StaircaseFillOp(Operation):
    def apply(self, grid):
        rows, cols = grid.shape
        vals = grid[grid != 0]
        if len(vals) == 0:
            return None
        unique, counts = np.unique(vals, return_counts=True)
        color = unique[np.argmax(counts)]

        row_widths = [int(np.sum(grid[r] != 0)) for r in range(rows)]
        start_w = min(row_widths) if row_widths else 1

        result = np.zeros_like(grid)
        for r in range(rows):
            w = min(start_w + r, cols)
            result[r, :w] = color
        return result

class ColumnStaircaseOp(Operation):
    def __init__(self, training_sets=None):
        self.training_sets = training_sets

    def apply(self, grid):
        rows, cols = grid.shape
        result = grid.copy()
        
        if self.training_sets:
            # Learn pattern: for each row, how many nonzero cols in output?
            # Use first training example to figure out the pattern
            arcset = self.training_sets[0]
            train_in = arcset.get_input_data().data()
            train_out = arcset.get_output_data().data()
            if train_in.shape[0] == rows:
                for r in range(rows):
                    train_count = int(np.sum(train_out[r] != 0))
                    # zero out everything past train_count nonzero columns
                    nonzero_cols = [c for c in range(cols) if result[r, c] != 0]
                    for c in nonzero_cols[train_count:]:
                        result[r, c] = 0
                return result
        
        # Fallback: drop one column per row from right
        for r in range(rows):
            if r > 0:
                result[r, cols - r:] = 0
        return result

class ReflectInteriorOutsideOp(Operation):
    def apply(self, grid):
        rows, cols = grid.shape
        result = grid.copy()

        rect_pixels = list(zip(*np.where(grid == 2)))
        if not rect_pixels:
            return None

        rect_rows = [r for r, c in rect_pixels]
        rect_cols = [c for r, c in rect_pixels]
        rmin, rmax = min(rect_rows), max(rect_rows)
        cmin, cmax = min(rect_cols), max(rect_cols)

        interior_pixels = []
        interior_color = None
        for r in range(rmin + 1, rmax):
            for c in range(cmin + 1, cmax):
                if grid[r, c] != 0 and grid[r, c] != 2:
                    interior_pixels.append((r, c))
                    interior_color = grid[r, c]

        if not interior_pixels:
            return None

        for r, c in interior_pixels:
            result[r, c] = 0

        for r, c in interior_pixels:
            new_r = 2 * rmin - r
            if 0 <= new_r < rows:
                result[new_r, c] = interior_color

        for r, c in interior_pixels:
            new_r = 2 * rmax - r
            if 0 <= new_r < rows:
                result[new_r, c] = interior_color

        return result

def flood_fill_background(grid, bg_color, fill_color):
    result = grid.copy()
    rows, cols = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    stack = []
    for r in range(rows):
        for c in [0, cols - 1]:
            if result[r, c] == bg_color:
                stack.append((r, c))
    for c in range(cols):
        for r in [0, rows - 1]:
            if result[r, c] == bg_color:
                stack.append((r, c))
    while stack:
        r, c = stack.pop()
        if not (0 <= r < rows and 0 <= c < cols):
            continue
        if visited[r, c]:
            continue
        if result[r, c] != bg_color:
            continue
        visited[r, c] = True
        result[r, c] = fill_color
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            stack.append((r + dr, c + dc))
    return result


class FillBackgroundAndInteriorOp(Operation):
    def __init__(self, bg_fill, interior_fill):
        self.bg_fill = bg_fill
        self.interior_fill = interior_fill

    def apply(self, grid):
        result = flood_fill_background(grid, 0, self.bg_fill)
        result[result == 0] = self.interior_fill
        return result

class ComposeOp(Operation):
    def __init__(self, ops):
        self.ops = ops

    def apply(self, grid):
        for op in self.ops:
            grid = op.apply(grid)
            if grid is None:
                return None
        return grid


def find_objects(grid):
    visited = np.zeros_like(grid, dtype=bool)
    objects = []

    rows, cols = grid.shape

    for r in range(rows):
        for c in range(cols):
            if grid[r, c] != 0 and not visited[r, c]:
                stack = [(r, c)]
                obj_pixels = []

                while stack:
                    rr, cc = stack.pop()
                    if (
                        0 <= rr < rows and
                        0 <= cc < cols and
                        not visited[rr, cc] and
                        grid[rr, cc] != 0
                    ):
                        visited[rr, cc] = True
                        obj_pixels.append((rr, cc))

                        stack.extend([
                            (rr+1, cc),
                            (rr-1, cc),
                            (rr, cc+1),
                            (rr, cc-1)
                        ])

                objects.append(obj_pixels)

    return objects

def find_objects_by_color(grid):
    """Find connected components separately for each color."""
    all_objects = []
    colors = np.unique(grid)
    for color in colors:
        if color == 0:
            continue
        visited = np.zeros_like(grid, dtype=bool)
        rows, cols = grid.shape
        for r in range(rows):
            for c in range(cols):
                if grid[r, c] == color and not visited[r, c]:
                    stack = [(r, c)]
                    obj_pixels = []
                    while stack:
                        rr, cc = stack.pop()
                        if (0 <= rr < rows and 0 <= cc < cols and
                                not visited[rr, cc] and grid[rr, cc] == color):
                            visited[rr, cc] = True
                            obj_pixels.append((rr, cc))
                            stack.extend([(rr+1,cc),(rr-1,cc),(rr,cc+1),(rr,cc-1)])
                    all_objects.append(obj_pixels)
    return all_objects

class MapObjectsOp(Operation):
    """
    Applies an operation to EACH object separately, then recombines them
    """
    def __init__(self, inner_op):
        self.inner_op = inner_op

    def apply(self, grid):
        objects = find_objects(grid)
        if not objects:
            return grid

        result = np.zeros_like(grid)

        for obj in objects:
            mask = np.zeros_like(grid)
            for r, c in obj:
                mask[r, c] = grid[r, c]

            transformed = self.inner_op.apply(mask)
            if transformed is None:
                return None

            transformed = TransformationLibrary.crop_nonzero(transformed)

            # find bounding box of original object
            rows = [r for r, _ in obj]
            cols = [c for _, c in obj]
            rmin, cmin = min(rows), min(cols)

            # place transformed object at original position
            for r in range(transformed.shape[0]):
                for c in range(transformed.shape[1]):
                    if transformed[r, c] != 0:
                        rr = rmin + r
                        cc = cmin + c
                        if 0 <= rr < result.shape[0] and 0 <= cc < result.shape[1]:
                            result[rr, cc] = transformed[r, c]

        return result


class SelectLargestObjectOp(Operation):
    def apply(self, grid):
        return TransformationLibrary.extract_largest_object(grid)


class SelectSmallestObjectOp(Operation):
    def apply(self, grid):
        return TransformationLibrary.extract_smallest_object(grid)

def is_closed_rectangle(grid, obj_pixels):
    rows = [r for r, c in obj_pixels]
    cols = [c for r, c in obj_pixels]
    rmin, rmax = min(rows), max(rows)
    cmin, cmax = min(cols), max(cols)
    expected = set()
    for r in range(rmin, rmax + 1):
        expected.add((r, cmin))
        expected.add((r, cmax))
    for c in range(cmin, cmax + 1):
        expected.add((rmin, c))
        expected.add((rmax, c))
    return expected.issubset(set(obj_pixels))


class RecolorLargestLoopOp(Operation):
    def apply(self, grid):
        objects = find_objects(grid)
        result = grid.copy()
        closed = [o for o in objects if is_closed_rectangle(grid, o)]
        if not closed:
            return None
        largest = max(closed, key=len)
        for r, c in largest:
            result[r, c] = 8
        return result

class RecolorAllLoopsOp(Operation):
    def apply(self, grid):
        objects = find_objects(grid)
        result = grid.copy()
        for obj in objects:
            if is_closed_rectangle(grid, obj):
                for r, c in obj:
                    result[r, c] = 8
        return result

class RecolorClosedLoopsByColorOp(Operation):
    """Find closed rectangles per-color (handles non-zero backgrounds)."""
    def apply(self, grid):
        objects = find_objects_by_color(grid)
        result = grid.copy()
        found_any = False
        for obj in objects:
            if len(obj) < 4:
                continue
            if is_closed_rectangle(grid, obj):
                for r, c in obj:
                    result[r, c] = 8
                found_any = True
        return result if found_any else None

class StackObjectsOp(Operation):
    def apply(self, grid):
        return TransformationLibrary.stack_objects_vertically(grid)

class FillRowIfSameEndsOp(Operation):
    def apply(self, grid):
        result = grid.copy()
        rows, cols = grid.shape

        for r in range(rows):
            nonzeros = [c for c in range(cols) if grid[r, c] != 0]

            if len(nonzeros) < 2:
                continue

            left = grid[r, nonzeros[0]]
            right = grid[r, nonzeros[-1]]

            if left == right:
                result[r, :] = left

        return result


class DrawLineFromPixelOp(Operation):
    def __init__(self, direction):  # "horizontal" or "vertical"
        self.direction = direction

    def apply(self, grid):
        result = grid.copy()
        found = find_unique_color_pixel(grid)
        if not found:
            return None

        color, (r, c) = found

        if self.direction == "horizontal":
            result[r, :] = color
        else:
            result[:, c] = color

        return result
    
class DrawHalfLineFromPixelOp(Operation):
    def __init__(self, direction):  # "up", "down", "left", "right"
        self.direction = direction

    def apply(self, grid):
        result = grid.copy()
        found = find_unique_color_pixel(grid)
        if not found:
            return None
        color, (r, c) = found

        if self.direction == "up":
            result[:r, c] = color
        elif self.direction == "down":
            result[r+1:, c] = color
        elif self.direction == "left":
            result[r, :c] = color
        elif self.direction == "right":
            result[r, c+1:] = color

        return result


class CompareHalvesCustomOp(Operation):
    def apply(self, grid):
        rows, cols = grid.shape

        # find divider
        divider = None
        for r in range(rows):
            if np.all(grid[r] == 4):
                divider = r
                break

        if divider is None:
            return None

        top = grid[:divider]
        bottom = grid[divider+1:]

        if top.shape != bottom.shape:
            return None

        result = np.zeros_like(top)

        for r in range(top.shape[0]):
            for c in range(cols):
                a = top[r, c]
                b = bottom[r, c]

                # learned rule (example heuristic)
                if a != 0 and b == 0:
                    result[r, c] = 3
                elif a == 0 and b != 0:
                    result[r, c] = 3

        return result

class RowWiseOp(Operation):
    def __init__(self, func):
        self.func = func

    def apply(self, grid):
        rows, cols = grid.shape
        result = grid.copy()

        for r in range(rows):
            result[r] = self.func(grid[r])

        return result

class ExpandRarestColorOp(Operation):
    def apply(self, grid):
        color = find_rarest_color(grid)
        if color is None:
            return None

        result = grid.copy()
        result[grid == color] = color  # trivial now, expand later

        return result

def find_rarest_color(grid):
    values, counts = np.unique(grid, return_counts=True)
    pairs = [(v, c) for v, c in zip(values, counts) if v != 0]

    if not pairs:
        return None

    return min(pairs, key=lambda x: x[1])[0]

def find_unique_color_pixel(grid):
    values, counts = np.unique(grid, return_counts=True)
    for v, c in zip(values, counts):
        if v != 0 and c == 1:
            coords = np.argwhere(grid == v)
            return (v, coords[0])
    return None

def find_minority_color_pixel(grid):
    """Find a pixel whose color appears fewer times than any other nonzero color."""
    values, counts = np.unique(grid, return_counts=True)
    pairs = [(v, c) for v, c in zip(values, counts) if v != 0]
    if not pairs:
        return None
    pairs.sort(key=lambda x: x[1])
    rarest_val = pairs[0][0]
    coords = np.argwhere(grid == rarest_val)
    return (rarest_val, coords[0])

def is_row_fill_problem(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return False

        rows, cols = inp.shape

        for r in range(rows):
            nonzeros = [c for c in range(cols) if inp[r, c] != 0]

            if len(nonzeros) < 2:
                continue

            left = inp[r, nonzeros[0]]
            right = inp[r, nonzeros[-1]]

            if left == right:
                # entire row should be filled
                if not np.all(out[r] == left):
                    return False

    return True

class Transformation:
    """
    Represents a single atomic transformation that can be applied to a grid
    Each transformation has a name, a function, and optional parameters
    """
    
    def __init__(self, name: str, func: Callable[..., np.ndarray], params: dict = None):
        """
        Initializing a transformation with a name, a function, and optional parameters
        """
        
        self.name = name
        self.func = func
        self.params = params if params is not None else {}
        
    def apply_transform(self, grid: np.ndarray) -> np.ndarray:
        """
        Apply this transformation to a grid and returns a transformed grid as numpy array
        """
        
        try:
            return self.func(grid, **self.params)
        except Exception as e:
            # This means the tranformation failed
            return None

class TransformationLibrary:
    """
    Collection of all atomic transformations that can be applied to ARC grids.
    Each method is a static transformation function.
    """
    # Spatial Tranformations
    @staticmethod
    def horizontal_flip(grid: np.ndarray) -> np.ndarray:
        """ Flip grid horizontally (left-right)"""
        return np.fliplr(grid)
    
    @staticmethod
    def vertical_flip(grid: np.ndarray) -> np.ndarray:
        """Flip grid vertically (up-down)"""
        return np.flipud(grid)
    
    @staticmethod
    def rotate_90(grid: np.ndarray) -> np.ndarray:
        """ Rotate 90 degrees counterclockwise"""
        return np.rot90(grid, k=1)
    
    @staticmethod
    def rotate_180(grid: np.ndarray) -> np.ndarray:
        """ Rotate 180 degrees"""
        return np.rot90(grid, k=2)
    
    @staticmethod
    def rotate_270(grid: np.ndarray) -> np.ndarray:
        """ Rotate 270 degrees counterclockwise"""
        return np.rot90(grid, k=3)
    
    @staticmethod
    def transpose(grid: np.ndarray) -> np.ndarray:
        """Transponse the grid (swap rows and columns)"""
        return grid.T.copy()
    
    @staticmethod
    def rotate(grid: np.ndarray, k: int) -> np.ndarray:
        """ Rotate k * 90 degrees counterclockwise
        k=1: 90, k=2:180,k=3: 270
        """
        return np.rot90(grid, k)
    @staticmethod
    def crop_nonzero(grid: np.ndarray) -> np.ndarray:
        rows = np.any(grid != 0, axis=1)
        cols = np.any(grid != 0, axis=0)

        if not rows.any() or not cols.any():
            return grid

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        return grid[rmin:rmax+1, cmin:cmax+1]
    @staticmethod
    def align_top_left(grid: np.ndarray) -> np.ndarray:
        objects = find_objects(grid)
        if not objects:
            return grid

        # combine all nonzero pixels
        coords = [(r, c) for obj in objects for (r, c) in obj]

        rows = [r for r, _ in coords]
        cols = [c for _, c in coords]

        rmin, cmin = min(rows), min(cols)

        result = np.zeros_like(grid)

        for r, c in coords:
            result[r - rmin, c - cmin] = grid[r, c]

        return result

    @staticmethod
    def extract_largest_object(grid: np.ndarray) -> np.ndarray:
        objects = find_objects(grid)
        if not objects:
            return grid

        largest = max(objects, key=len)

        mask = np.zeros_like(grid)
        for r, c in largest:
            mask[r, c] = grid[r, c]

        return TransformationLibrary.crop_nonzero(mask)
    @staticmethod
    def extract_smallest_object(grid: np.ndarray) -> np.ndarray:
        objects = find_objects(grid)
        if not objects:
            return grid

        smallest = min(objects, key=len)

        mask = np.zeros_like(grid)
        for r, c in smallest:
            mask[r, c] = grid[r, c]

        return TransformationLibrary.crop_nonzero(mask)
    @staticmethod
    def remove_most_common_color(grid: np.ndarray) -> np.ndarray:
        values, counts = np.unique(grid, return_counts=True)
        most_common = values[np.argmax(counts)]

        result = grid.copy()
        result[result == most_common] = 0
        return result
    @staticmethod
    def keep_color(grid: np.ndarray, color: int) -> np.ndarray:
        result = np.zeros_like(grid)
        result[grid == color] = color
        return result

    @staticmethod
    def shift(grid: np.ndarray, dr: int, dc: int) -> np.ndarray:
        result = np.zeros_like(grid)
        rows, cols = grid.shape

        for r in range(rows):
            for c in range(cols):
                if grid[r, c] != 0:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        result[nr, nc] = grid[r, c]

        return result
    
    @staticmethod
    def mirror_ud(grid: np.ndarray) -> np.ndarray:
        rows = grid.shape[0]
        mid = rows // 2

        result = grid.copy()

        # Top half
        top = grid[:mid]

        # Reflect vertically (flip up-down)
        reflected = np.flipud(top)

        result[mid:mid + reflected.shape[0]] = reflected

        return result
    @staticmethod
    def mirror_du(grid: np.ndarray) -> np.ndarray:
        rows = grid.shape[0]
        mid = rows // 2

        result = grid.copy()

        bottom = grid[mid:]
        reflected = np.flipud(bottom)

        result[:reflected.shape[0]] = reflected

        return result
    @staticmethod
    def mirror_lr(grid: np.ndarray) -> np.ndarray:
        cols = grid.shape[1]
        mid = cols // 2

        result = grid.copy()

        left = grid[:, :mid]
        reflected = np.fliplr(left)

        result[:, mid:mid + reflected.shape[1]] = reflected

        return result
    @staticmethod
    def mirror_rl(grid: np.ndarray) -> np.ndarray:
        cols = grid.shape[1]
        mid = cols // 2

        result = grid.copy()

        right = grid[:, mid:]
        reflected = np.fliplr(right)

        result[:, :reflected.shape[1]] = reflected

        return result
    @staticmethod
    def intersect_sides_at_divider(grid: np.ndarray) -> np.ndarray:
        rows, cols = grid.shape

        # Find divider column (assume single color divider)
        divider_col = None
        for c in range(cols):
            if len(np.unique(grid[:, c])) == 1 and grid[0, c] != 0:
                divider_col = c
                break

        if divider_col is None:
            return None

        left = grid[:, :divider_col]
        right = grid[:, divider_col+1:]

        if left.shape != right.shape:
            return None

        result = np.zeros_like(left)

        for r in range(left.shape[0]):
            for c in range(left.shape[1]):
                if left[r, c] == 1 and right[r, c] == 1:
                    result[r, c] = 2

        return result
    
    @staticmethod
    def compare_halves_intersection(grid: np.ndarray) -> np.ndarray:
        """
        Split grid at horizontal row of color 4.
        Return grid of top-half size where cells are 3
        if both halves are non-zero at that position.
        """
        rows, cols = grid.shape

        # Find divider row (must be full row of 4s)
        divider = None
        for r in range(rows):
            if np.all(grid[r] == 4):
                divider = r
                break

        if divider is None:
            return None

        top = grid[:divider]
        bottom = grid[divider+1:]

        if top.shape != bottom.shape:
            return None

        result = np.zeros_like(top)

        for r in range(top.shape[0]):
            for c in range(cols):
                if top[r, c] != 0 and bottom[r, c] != 0:
                    result[r, c] = 3

        return result
    @staticmethod
    def compare_halves_zero_intersection(grid: np.ndarray) -> np.ndarray:
        """
        Split grid at horizontal row of color 4.
        Return grid where cells are 3 if both halves are zero.
        """
        rows, cols = grid.shape

        divider = None
        for r in range(rows):
            if np.all(grid[r] == 4):
                divider = r
                break

        if divider is None:
            return None

        top = grid[:divider]
        bottom = grid[divider+1:]

        if top.shape != bottom.shape:
            return None

        result = np.zeros_like(top)

        for r in range(top.shape[0]):
            for c in range(cols):
                if top[r, c] == 0 and bottom[r, c] == 0:
                    result[r, c] = 3

        return result
    @staticmethod
    def compare_halves_union(grid: np.ndarray) -> np.ndarray:
        """
        Split grid at horizontal row of color 4.
        Return grid where cells are 3 if either half is non-zero.
        """
        rows, cols = grid.shape

        divider = None
        for r in range(rows):
            if np.all(grid[r] == 4):
                divider = r
                break

        if divider is None:
            return None

        top = grid[:divider]
        bottom = grid[divider+1:]

        if top.shape != bottom.shape:
            return None

        result = np.zeros_like(top)

        for r in range(top.shape[0]):
            for c in range(cols):
                if top[r, c] != 0 or bottom[r, c] != 0:
                    result[r, c] = 3

        return result
    @staticmethod
    def compare_vertical_halves_xor_learned(grid: np.ndarray, train_pairs=None) -> np.ndarray:
        import itertools
        import numpy as np

        def apply_op(l, r, op_name):
            """Apply a binary operation between two binary masks and return a 0/3 grid."""
            if op_name == "xor":
                mask = l ^ r
            elif op_name == "nor":
                mask = ((l == 0) & (r == 0)).astype(int)
            elif op_name == "and":
                mask = l & r
            elif op_name == "or":
                mask = l | r
            elif op_name == "xnor":
                mask = (l == r).astype(int)
            elif op_name == "left_only":
                mask = (l == 1) & (r == 0)
            elif op_name == "right_only":
                mask = (l == 0) & (r == 1)
            else:
                return None
            return mask.astype(int) * 3

        def find_divider(inp):
            for c in range(inp.shape[1]):
                if np.all(inp[:, c] == inp[0, c]) and inp[0, c] != 0:
                    return c
            return None

        rows, cols = grid.shape
        divider = find_divider(grid)
        if divider is None:
            return None

        left = grid[:, :divider]
        right = grid[:, divider + 1:]
        if left.shape != right.shape:
            return None

        L = (left != 0).astype(int)
        R = (right != 0).astype(int)

        ops = ["nor", "xor", "and", "or", "xnor", "left_only", "right_only"]

        # Default: no permutation, nor operation (fits f2829549 and similar NOR problems)
        best_op = "nor"
        best_perm = tuple(range(L.shape[1]))

        if train_pairs is not None:
            best_score = -1

            for op_name in ops:
                for perm in itertools.permutations(range(L.shape[1])):
                    score = 0
                    valid = False

                    for inp, out in train_pairs:
                        inp = np.array(inp)
                        out = np.array(out)

                        d = find_divider(inp)
                        if d is None:
                            continue

                        l = (inp[:, :d] != 0).astype(int)
                        r = (inp[:, d + 1:] != 0).astype(int)

                        if l.shape != r.shape or out.shape != l.shape:
                            continue

                        r_perm = r[:, list(perm)]
                        pred = apply_op(l, r_perm, op_name)
                        if pred is None:
                            continue

                        valid = True
                        score += np.sum(pred == out)

                    if valid and score > best_score:
                        best_score = score
                        best_op = op_name
                        best_perm = perm

        R_perm = R[:, list(best_perm)]
        result = apply_op(L, R_perm, best_op)
        return result

    @staticmethod
    def draw_spiral(grid: np.ndarray, train_pairs=None, **kwargs) -> np.ndarray:
        """
        Draws a clockwise inward spiral on an all-zero grid.

        Generalizations over the original:
        - Handles non-square (rectangular) grids by alternating H-based and
        W-based arm lengths instead of using max(H,W) for everything.
        - Learns the spiral color from training pair outputs instead of
        hardcoding color=3.
        """
        rows, cols = grid.shape

        # Only apply if input is all zeros
        if np.any(grid != 0):
            return None

        # --- Learn spiral color from training outputs, default to 3 ---
        color = 3
        if train_pairs is not None:
            for inp, out in train_pairs:
                out_arr = np.array(out)
                nonzero_vals = out_arr[out_arr != 0]
                if len(nonzero_vals) > 0:
                    vals, counts = np.unique(nonzero_vals, return_counts=True)
                    color = int(vals[np.argmax(counts)])
                    break

        result = np.zeros((rows, cols), dtype=grid.dtype)

        # --- Build arm length sequence for H x W rectangle ---
        # Arms alternate between horizontal (W-based) and vertical (H-based):
        #   Arm 0 (R): W-1
        #   Arm 1 (D): H-1
        #   Arm 2 (L): W-1       <- same as arm 0
        #   Arm 3 (U): H-3       <- H-1 minus 2 (leaves 2-row gap for next ring)
        #   Arm 4 (R): W-3       <- W-1 minus 2
        #   Arm 5 (D): H-5       <- H-3 minus 2
        #   Arm 6 (L): W-5       <- W-3 minus 2
        #   ...continuing until both w and h reach 0
        H, W = rows, cols
        arms = []
        w = W - 1   # current horizontal arm length
        h = H - 1   # current vertical arm length

        arms.append(w)   # Arm 0: R, W-1
        arms.append(h)   # Arm 1: D, H-1
        arms.append(w)   # Arm 2: L, W-1  (same w, not yet decremented)
        h -= 2           # decrement H for U arm (and all future D/U arms)
        w -= 2           # decrement W for next R/L arms

        dir_idx = 3      # next arm is U (index 3)
        while h > 0 or w > 0:
            which = dir_idx % 4
            if which in (1, 3):  # D or U: consume h
                if h <= 0:
                    break
                arms.append(h)
                h -= 2
            else:                # R or L: consume w
                if w <= 0:
                    break
                arms.append(w)
                w -= 2
            dir_idx += 1

        # --- Draw the spiral ---
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # R, D, L, U
        r, c = 0, 0
        result[r, c] = color

        for arm_idx, arm_len in enumerate(arms):
            dr, dc = directions[arm_idx % 4]
            for _ in range(arm_len):
                r += dr
                c += dc
                if 0 <= r < rows and 0 <= c < cols:
                    result[r, c] = color

        return result

    @staticmethod
    def diagonal_rays_from_point(grid: np.ndarray, **kwargs) -> np.ndarray:
        """
        Finds the single non-zero cell in the grid and draws 4 diagonal rays
        (upper-left, upper-right, lower-left, lower-right) from that point,
        each extending until it hits the grid boundary.

        The source cell itself keeps its color. All ray cells are set to the
        same color as the source.

        Returns None if the grid has zero or more than one non-zero value.
        """
        rows, cols = grid.shape
        nonzero = list(zip(*np.where(grid != 0)))

        if len(nonzero) != 1:
            return None

        pr, pc = nonzero[0]
        color = int(grid[pr, pc])

        result = np.zeros((rows, cols), dtype=grid.dtype)
        result[pr, pc] = color

        for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            r, c = pr + dr, pc + dc
            while 0 <= r < rows and 0 <= c < cols:
                result[r, c] = color
                r += dr
                c += dc

        return result
    @staticmethod
    def expand_points_to_macro_blocks(grid: np.ndarray, block_size: int = 3, fill_color: int = 1, target_color: int = None) -> np.ndarray:
        """
        Each pixel of target_color expands to its containing block_size x block_size region.
        
        - grid is partitioned into macro blocks of size block_size x block_size
        - if any target pixel exists inside a block → fill entire block with fill_color
        """
        rows, cols = grid.shape
        
        # Auto-detect target color if not provided
        if target_color is None:
            vals, counts = np.unique(grid, return_counts=True)
            candidates = [(v, c) for v, c in zip(vals, counts) if v != 0]
            if not candidates:
                return None
            target_color = candidates[0][0]  # typically 5 in this problem

        result = np.zeros_like(grid)

        for r in range(rows):
            for c in range(cols):
                if grid[r, c] == target_color:
                    br = (r // block_size) * block_size
                    bc = (c // block_size) * block_size

                    result[br:br+block_size, bc:bc+block_size] = fill_color

        return result
    
    @staticmethod
    def stack_objects_vertically(grid: np.ndarray) -> np.ndarray:
        objects = find_objects(grid)
        if not objects:
            return grid

        result = []
        for obj in objects:
            mask = np.zeros_like(grid)
            for r, c in obj:
                mask[r, c] = grid[r, c]
            cropped = TransformationLibrary.crop_nonzero(mask)
            result.append(cropped)

        # stack vertically
        height = sum(o.shape[0] for o in result)
        width = max(o.shape[1] for o in result)

        final = np.zeros((height, width), dtype=grid.dtype)

        r_offset = 0
        for o in result:
            final[r_offset:r_offset+o.shape[0], :o.shape[1]] = o
            r_offset += o.shape[0]

        return final
    @staticmethod
    def merge_halves_at_divider(grid: np.ndarray) -> np.ndarray:
        """Split at a full row of a single color, overlay top and bottom halves."""
        rows, cols = grid.shape
        divider = None
        divider_color = None
        for r in range(rows):
            unique_in_row = np.unique(grid[r])
            if len(unique_in_row) == 1 and unique_in_row[0] != 0:
                divider = r
                divider_color = int(unique_in_row[0])
                break
        if divider is None:
            return None
        top = grid[:divider]
        bottom = grid[divider+1:]
        if top.shape != bottom.shape:
            return None
        result = np.zeros_like(top)
        for r in range(top.shape[0]):
            for c in range(cols):
                if top[r, c] != 0:
                    result[r, c] = top[r, c]
                elif bottom[r, c] != 0:
                    result[r, c] = bottom[r, c]
        return result
    # Color Transformations
    @staticmethod
    def color_map(grid: np.ndarray, mapping: dict) -> np.ndarray:
        """
        Map colors according to a dictionary
        Example: {1: 2, 3:4} -> changes all 1s to 2s and all 3s to 4s
        """
        result = grid.copy()
        for old_color, new_color in mapping.items():
            result[grid == old_color] = new_color
        return result
    @staticmethod
    def fill_color(grid: np.ndarray, color: int) -> np.ndarray:
        return np.full_like(grid, color)
    @staticmethod
    def recolor_border(grid: np.ndarray) -> np.ndarray:
        result = grid.copy()
        rows, cols = grid.shape

        for r in range(rows):
            for c in range(cols):
                if grid[r, c] != 0:
                    neighbors = [
                        (r+1, c), (r-1, c),
                        (r, c+1), (r, c-1)
                    ]
                    for nr, nc in neighbors:
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if grid[nr, nc] == 0:
                                values = np.unique(grid[grid != 0])
                                new_color = values[-1]  # reuse existing color

                                result[r, c] = new_color
                                break

        return result
    @staticmethod
    def fill_bounding_box(grid: np.ndarray) -> np.ndarray:
        rows = np.any(grid != 0, axis=1)
        cols = np.any(grid != 0, axis=0)

        if not rows.any() or not cols.any():
            return grid

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        result = np.zeros_like(grid)

        # fill entire bounding box with most frequent color
        values, counts = np.unique(grid[grid != 0], return_counts=True)
        fill_color = values[np.argmax(counts)]

        result[rmin:rmax+1, cmin:cmax+1] = fill_color
        return result
    @staticmethod
    def swap_inner_outer(grid: np.ndarray) -> np.ndarray:
        result = grid.copy()

        rows, cols = grid.shape
        center_r, center_c = rows // 2, cols // 2

        center_color = grid[center_r, center_c]

        # find border color
        border_color = None
        for r in range(rows):
            for c in range(cols):
                if r in [0, rows-1] or c in [0, cols-1]:
                    if grid[r, c] != 0:
                        border_color = grid[r, c]
                        break

        if border_color is None:
            return grid

        result[grid == center_color] = border_color
        result[grid == border_color] = center_color

        return result
    @staticmethod
    def recolor_object_interior(grid: np.ndarray) -> np.ndarray:
        objects = find_objects(grid)
        result = grid.copy()

        for obj in objects:
            interior = get_object_interior(grid, obj)

            # choose a new color (example: smallest nonzero color + 1)
            values = np.unique(grid[grid != 0])
            new_color = (max(values) + 1) % 10

            for r, c in interior:
                result[r, c] = new_color

        return result
    @staticmethod
    def fill_holes(grid: np.ndarray) -> np.ndarray:
        result = grid.copy()
        rows, cols = grid.shape

        for r in range(1, rows-1):
            for c in range(1, cols-1):
                if grid[r, c] == 0:
                    neighbors = [
                        grid[r+1, c], grid[r-1, c],
                        grid[r, c+1], grid[r, c-1]
                    ]
                    if all(n == neighbors[0] and n != 0 for n in neighbors):
                        result[r, c] = neighbors[0]

        return result
    @staticmethod
    def minority_mask_recolor(grid: np.ndarray) -> np.ndarray:
        vals, counts = np.unique(grid, return_counts=True)
        nonzero = [(v, c) for v, c in zip(vals, counts) if v != 0]

        if len(nonzero) != 2:
            return None

        # sort by frequency
        nonzero.sort(key=lambda x: x[1])
        minority = nonzero[0][0]
        majority = nonzero[1][0]

        mask = (grid == minority)

        # --- detect symmetric cross pattern ---
        coords = np.argwhere(mask)
        if len(coords) > 0:
            rows = coords[:, 0]
            cols = coords[:, 1]

            # check symmetry around center
            center_r = (rows.min() + rows.max()) // 2
            center_c = (cols.min() + cols.max()) // 2

            symmetric = True
            for r, c in coords:
                if not mask[2*center_r - r, 2*center_c - c]:
                    symmetric = False
                    break
        else:
            symmetric = False

        # choose fill color
        fill_color = minority if symmetric else majority

        result = np.zeros_like(grid)
        result[mask] = fill_color

        return result
    @staticmethod
    def learned_mask_recolor(grid: np.ndarray, mask_color: int) -> np.ndarray:
        vals = [v for v in np.unique(grid) if v != 0]
        if len(vals) != 2:
            return None

        # the other color becomes fill
        other_color = [v for v in vals if v != mask_color]
        if len(other_color) != 1:
            return None

        fill_color = other_color[0]

        result = np.zeros_like(grid)
        result[grid == mask_color] = fill_color

        return result
    
def get_object_interior(grid, obj_pixels):
    interior = []

    for r, c in obj_pixels:
        neighbors = [
            (r+1,c),(r-1,c),(r,c+1),(r,c-1)
        ]
        if all(
            0 <= nr < grid.shape[0] and
            0 <= nc < grid.shape[1] and
            grid[nr,nc] != 0
            for nr,nc in neighbors
        ):
            interior.append((r,c))

    return interior

def detect_pure_rotation(training_sets):
    for k in [1,2,3]:
        all_match = True

        for arcset in training_sets:
            inp = arcset.get_input_data().data()
            out = arcset.get_output_data().data()

            if not np.array_equal(np.rot90(inp, k), out):
                all_match = False
                break

        if all_match:
            return k

    return None

def detect_pure_shift(training_sets):
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            if dr == 0 and dc == 0:
                continue
            all_match = True
            for arcset in training_sets:
                inp = arcset.get_input_data().data()
                out = arcset.get_output_data().data()
                if inp.shape != out.shape:
                    all_match = False
                    break
                pred = TransformationLibrary.shift(inp, dr, dc)
                if not np.array_equal(pred, out):
                    all_match = False
                    break
            if all_match:
                return (dr, dc)
    return None

def detect_move_toward_anchor(training_sets):
    """
    Detects: color 3 moves one step toward color 4 (anchor stays fixed).
    Strictly validates every training example.
    """
    mover_color = None
    anchor_color = None

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        if inp.shape != out.shape:
            return None

        # Find all nonzero positions in input and output
        in_pts = set(map(tuple, np.argwhere(inp != 0).tolist()))
        out_pts = set(map(tuple, np.argwhere(out != 0).tolist()))

        if len(in_pts) != len(out_pts):
            return None

        moved_from = in_pts - out_pts
        moved_to = out_pts - in_pts

        # Allow zero moves (anchor-only examples where 3 is already adjacent)
        if len(moved_from) == 0 and len(moved_to) == 0:
            continue

        if len(moved_from) != 1 or len(moved_to) != 1:
            return None

        fr = list(moved_from)[0]
        to = list(moved_to)[0]
        this_mover_color = int(inp[fr[0], fr[1]])

        # The moved-to cell must be empty in the input
        if inp[to[0], to[1]] != 0:
            return None

        # Find anchor: stationary nonzero pixel with different color
        stationary = in_pts & out_pts
        anchor_candidates = [
            (r, c) for (r, c) in stationary
            if int(inp[r, c]) != this_mover_color
        ]
        if len(anchor_candidates) != 1:
            return None

        ar, ac = anchor_candidates[0]
        this_anchor_color = int(inp[ar, ac])

        # Verify anchor didn't change color
        if int(out[ar, ac]) != this_anchor_color:
            return None

        # Verify the move is exactly one step toward the anchor
        dr_to_anchor = ar - fr[0]
        dc_to_anchor = ac - fr[1]
        step_r = (1 if dr_to_anchor > 0 else -1 if dr_to_anchor < 0 else 0)
        step_c = (1 if dc_to_anchor > 0 else -1 if dc_to_anchor < 0 else 0)
        actual_dr = to[0] - fr[0]
        actual_dc = to[1] - fr[1]

        if (actual_dr, actual_dc) != (step_r, step_c):
            return None

        # Check consistency
        if mover_color is None:
            mover_color = this_mover_color
            anchor_color = this_anchor_color
        elif mover_color != this_mover_color or anchor_color != this_anchor_color:
            return None

    return (mover_color, anchor_color) if mover_color is not None else None

def detect_color_mapping(training_sets):
    global_mapping = {}

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return None

        for in_color, out_color in zip(inp.flatten(), out.flatten()):
            if in_color in global_mapping:
                if global_mapping[in_color] != out_color:
                    return None
            else:
                global_mapping[in_color] = out_color

    # remove identity mappings
    mapping = {
        k: v for k, v in global_mapping.items()
        if k != v
    }

    return mapping if mapping else None
def detect_object_count_change(training_sets):
    counts = []

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        in_objs = len(find_objects(inp))
        out_objs = len(find_objects(out))

        counts.append((in_objs, out_objs))

    return counts

def detect_uniform_output(training_sets):
    colors = []

    for arcset in training_sets:
        out = arcset.get_output_data().data()
        if len(np.unique(out)) == 1:
            colors.append(np.unique(out)[0])
        else:
            return None

    if len(set(colors)) == 1:
        return colors[0]

    return None




def detect_pattern_type(training_sets):
    shape_same = True
    color_change = False
    object_count_same = True

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            shape_same = False

        if not np.array_equal(np.unique(inp), np.unique(out)):
            color_change = True

        if len(find_objects(inp)) != len(find_objects(out)):
            object_count_same = False

    # Heuristic classification
    if shape_same and not color_change:
        return "spatial_transform"

    if shape_same and color_change:
        return "color_transform"

    if not shape_same and object_count_same:
        return "object_extraction"

    if not shape_same and not object_count_same:
        return "object_restructure"

    return "unknown"

def safe_match_score(pred, out):
    if pred is None:
        return -1.0

    if pred.shape != out.shape:
        return -1.0  # strong penalty for wrong shape

    return np.sum(pred == out) / out.size

    

def detect_single_color_replacement(training_sets):
    color = None

    for arcset in training_sets:
        out = arcset.get_output_data().data()

        unique_colors = np.unique(out)

        if len(unique_colors) != 1:
            return None

        if color is None:
            color = unique_colors[0]
        elif color != unique_colors[0]:
            return None

    return color

def detect_staircase_pattern(training_sets):
    """Returns True if outputs are staircase-shaped filled triangles."""
    for arcset in training_sets:
        out = arcset.get_output_data().data()
        nonzero_counts = [np.sum(out[r] != 0) for r in range(out.shape[0])]
        if len(nonzero_counts) < 2:
            return False
        diffs = [nonzero_counts[i+1] - nonzero_counts[i] for i in range(len(nonzero_counts)-1)]
        if not all(d == 1 for d in diffs):
            return False
    return True

def detect_column_staircase(training_sets):
    """Detects if each row progressively loses the rightmost nonzero column."""
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        if inp.shape != out.shape:
            return False
        rows, cols = out.shape
        counts = [int(np.sum(out[r] != 0)) for r in range(rows)]
        if len(counts) < 2:
            return False
        # Allow counts to be non-increasing (each row <= previous row nonzero count)
        for i in range(len(counts)-1):
            if counts[i] < counts[i+1]:
                return False
        # Must have at least some decrease
        if counts[0] == counts[-1]:
            return False
    return True

def detect_frequency_staircase(training_sets):
    """
    Detects the pattern where each color appears in output row r
    iff its frequency in the input is > r.
    Colors are sorted by frequency descending across columns.
    """
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        vals, cnts = np.unique(inp, return_counts=True)
        color_freqs = sorted(
            [(int(v), int(c)) for v, c in zip(vals, cnts) if v != 0],
            key=lambda x: -x[1]
        )

        if not color_freqs:
            return False

        n_colors = len(color_freqs)
        max_freq = color_freqs[0][1]

        if out.shape != (max_freq, n_colors):
            return False

        for r in range(max_freq):
            col_idx = 0
            for color, freq in color_freqs:
                expected = color if freq > r else 0
                if int(out[r, col_idx]) != expected:
                    return False
                col_idx += 1

    return True

def find_minority_line_direction(grid):
    found = find_minority_color_pixel(grid)
    if not found:
        return None
    color, (r, c) = found
    r, c = int(r), int(c)
    rows, cols = grid.shape

    def count_zeros_skipping_nonzero(dr, dc):
        """Count zeros in this direction, skipping over any nonzero cells."""
        total_zeros = 0
        rr, cc = r + dr, c + dc
        while 0 <= rr < rows and 0 <= cc < cols:
            if grid[rr, cc] == 0:
                total_zeros += 1
            rr += dr
            cc += dc
        return total_zeros

    scores = {
        'up':    count_zeros_skipping_nonzero(-1, 0),
        'down':  count_zeros_skipping_nonzero(1, 0),
        'left':  count_zeros_skipping_nonzero(0, -1),
        'right': count_zeros_skipping_nonzero(0, 1),
    }

    best_dir = max(scores, key=lambda d: scores[d])
    if scores[best_dir] == 0:
        return None

    return (color, r, c, best_dir)

def detect_minority_pixel_line(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        if inp.shape != out.shape:
            return False

        result_info = find_minority_line_direction(inp)
        if not result_info:
            return False

        color, r, c, direction = result_info
        rows, cols = inp.shape

        dr = {'up': -1, 'down': 1, 'left': 0, 'right': 0}[direction]
        dc = {'up': 0, 'down': 0, 'left': -1, 'right': 1}[direction]

        # Build expected output: fill only zero cells in that direction
        pred = inp.copy()
        rr, cc = r + dr, c + dc
        while 0 <= rr < rows and 0 <= cc < cols:
            if inp[rr, cc] == 0:
                pred[rr, cc] = color
            rr += dr
            cc += dc

        if not np.array_equal(pred, out):
            return False

    return True

def detect_fourfold_tiling(training_sets):
    """
    Detects if output is 4-fold tiling of input (2x2 tile with reflections).
    Returns True if output = [[inp, fliplr(inp)], [flipud(inp), rot180(inp)]]
    """
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        rows, cols = inp.shape
        expected_rows, expected_cols = rows * 2, cols * 2
        if out.shape != (expected_rows, expected_cols):
            return False
        top_left = out[:rows, :cols]
        top_right = out[:rows, cols:]
        bot_left = out[rows:, :cols]
        bot_right = out[rows:, cols:]
        if not np.array_equal(top_left, inp):
            return False
        if not np.array_equal(top_right, np.fliplr(inp)):
            return False
        if not np.array_equal(bot_left, np.flipud(inp)):
            return False
        if not np.array_equal(bot_right, np.rot90(inp, 2)):
            return False
    return True


def detect_xor_two_halves(training_sets):

    color_out = None
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        rows, cols = inp.shape
        if rows % 2 != 0:
            return None
        half = rows // 2
        if out.shape != (half, cols):
            return None
        top = inp[:half]
        bot = inp[half:]
        top_colors = set(np.unique(top).tolist()) - {0}
        bot_colors = set(np.unique(bot).tolist()) - {0}
        if len(top_colors) != 1 or len(bot_colors) != 1:
            return None
        color_a = int(list(top_colors)[0])
        color_b = int(list(bot_colors)[0])
        out_colors = set(np.unique(out).tolist()) - {0}
        if len(out_colors) != 1:
            return None
        c_out = int(list(out_colors)[0])
        expected = np.where((top == color_a) ^ (bot == color_b), c_out, 0)
        if not np.array_equal(expected, out):
            return None
        if color_out is None:
            color_out = c_out
        elif color_out != c_out:
            return None
    return color_out


def solve_xor_two_halves(training_sets, test_input):
    color_out = detect_xor_two_halves(training_sets)
    if color_out is None:
        return None
    rows, cols = test_input.shape
    if rows % 2 != 0:
        return None
    half = rows // 2
    top = test_input[:half]
    bot = test_input[half:]
    top_colors = set(np.unique(top).tolist()) - {0}
    bot_colors = set(np.unique(bot).tolist()) - {0}
    if len(top_colors) != 1 or len(bot_colors) != 1:
        return None
    color_a = int(list(top_colors)[0])
    color_b = int(list(bot_colors)[0])
    result = np.where((top == color_a) ^ (bot == color_b), color_out, 0)
    return result.astype(test_input.dtype)


def detect_or_two_panels(training_sets):
    result_params = None
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        rows, cols = inp.shape
        div_col = None
        for c in range(cols):
            unique_vals = np.unique(inp[:, c])
            if len(unique_vals) == 1 and unique_vals[0] != 0:
                left_width = c
                right_width = cols - c - 1
                if left_width == right_width:
                    div_col = c
                    break
        if div_col is None:
            return None
        left = inp[:, :div_col]
        right = inp[:, div_col + 1:]
        if left.shape[1] == 0 or right.shape[1] == 0:
            return None
        if out.shape != left.shape:
            return None
        panel_colors_left = set(np.unique(left).tolist()) - {0}
        panel_colors_right = set(np.unique(right).tolist()) - {0}
        shared = panel_colors_left & panel_colors_right
        if len(shared) != 1:
            return None
        panel_color = int(list(shared)[0])
        expected = np.where((left == panel_color) | (right == panel_color), 1, 0)
        if not np.array_equal(expected, out):
            return None
        if result_params is None:
            result_params = (div_col, panel_color)
    return result_params


def solve_or_two_panels(training_sets, test_input):
    params = detect_or_two_panels(training_sets)
    if params is None:
        return None
    div_col, panel_color = params
    rows, cols = test_input.shape
    if div_col >= cols:
        return None
    left = test_input[:, :div_col]
    right = test_input[:, div_col + 1:]
    if left.shape[1] == 0 or right.shape[1] == 0:
        return None
    result = np.where((left == panel_color) | (right == panel_color), 1, 0)
    return result.astype(test_input.dtype)


def detect_count_inside_rectangle(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        if out.shape != (3, 3):
            return None
        ones = np.argwhere(inp == 1)
        if len(ones) == 0:
            return None
        r_min, c_min = int(ones[:, 0].min()), int(ones[:, 1].min())
        r_max, c_max = int(ones[:, 0].max()), int(ones[:, 1].max())
        if r_max <= r_min or c_max <= c_min:
            return None
        interior = inp[r_min + 1:r_max, c_min + 1:c_max]
        non_bg = int(np.sum((interior != 0) & (interior != 1)))
        colors = [int(v) for v in np.unique(inp) if v not in [0, 1]]
        if not colors:
            return None
        color = colors[0]
        expected = np.zeros((3, 3), dtype=int)
        for k in range(min(non_bg, 9)):
            expected[k // 3][k % 3] = color
        if not np.array_equal(expected, out):
            return None
    return True


def solve_count_inside_rectangle(training_sets, test_input):
    if detect_count_inside_rectangle(training_sets) is None:
        return None
    ones = np.argwhere(test_input == 1)
    if len(ones) == 0:
        return None
    r_min, c_min = int(ones[:, 0].min()), int(ones[:, 1].min())
    r_max, c_max = int(ones[:, 0].max()), int(ones[:, 1].max())
    if r_max <= r_min or c_max <= c_min:
        return None
    interior = test_input[r_min + 1:r_max, c_min + 1:c_max]
    non_bg = int(np.sum((interior != 0) & (interior != 1)))
    colors = [int(v) for v in np.unique(test_input) if v not in [0, 1]]
    if not colors:
        return None
    color = colors[0]
    result = np.zeros((3, 3), dtype=test_input.dtype)
    for k in range(min(non_bg, 9)):
        result[k // 3][k % 3] = color
    return result


def detect_panel_overlay_test(training_sets):

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        h, w = inp.shape

        # MUST be odd width
        if w % 2 == 0:
            return None

        mid = w // 2

        left = inp[:, :mid]
        right = inp[:, mid + 1:]

        if left.shape != right.shape:
            return None
        if out.shape != left.shape:
            return None

        overlap = (left != 0) & (right != 0)

        if np.any(overlap):
            expected = left
        else:
            expected = left.copy()
            mask = (right != 0)
            expected[mask] = right[mask]

        if not np.array_equal(expected, out):
            return None

    return True

def solve_panel_overlay_test(training_sets, test_input):
    if detect_panel_overlay_test(training_sets) is None:
        return None

    h, w = test_input.shape

    if w % 2 == 0:
        return None

    mid = w // 2

    left = test_input[:, :mid]
    right = test_input[:, mid + 1:]

    if left.shape != right.shape:
        return None

    overlap = (left != 0) & (right != 0)

    if np.any(overlap):
        return left.copy().astype(test_input.dtype)

    out = left.copy()
    mask = (right != 0)
    out[mask] = right[mask]

    return out.astype(test_input.dtype)


#detect_tile_3x3 and solve_tile_3x3
def detect_tile_3x3(training_sets):
    """Detect if output is a 3x3 tiling of the input with rotations."""
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        rows, cols = inp.shape
        if out.shape != (rows * 3, cols * 3):
            return None
    # Try to figure out the tiling pattern from the first training example
    arcset = training_sets[0]
    inp = arcset.get_input_data().data()
    out = arcset.get_output_data().data()
    rows, cols = inp.shape
    
    variants = {
        'orig': inp,
        'fliplr': np.fliplr(inp),
        'flipud': np.flipud(inp),
        'rot90': np.rot90(inp, 1),
        'rot180': np.rot90(inp, 2),
        'rot270': np.rot90(inp, 3),
        'fliplr_flipud': np.flipud(np.fliplr(inp)),
        'fliplr_rot90': np.rot90(np.fliplr(inp), 1),
        'fliplr_rot270': np.rot90(np.fliplr(inp), 3),
    }
    
    pattern = []
    for i in range(3):
        row_pat = []
        for j in range(3):
            cell = out[i*rows:(i+1)*rows, j*cols:(j+1)*cols]
            found = None
            for name, v in variants.items():
                if np.array_equal(cell, v):
                    found = name
                    break
            if found is None:
                return None
            row_pat.append(found)
        pattern.append(row_pat)
    
    # Verify pattern holds across all training examples
    for arcset in training_sets[1:]:
        inp2 = arcset.get_input_data().data()
        out2 = arcset.get_output_data().data()
        rows2, cols2 = inp2.shape
        variants2 = {
            'orig': inp2,
            'fliplr': np.fliplr(inp2),
            'flipud': np.flipud(inp2),
            'rot90': np.rot90(inp2, 1),
            'rot180': np.rot90(inp2, 2),
            'rot270': np.rot90(inp2, 3),
            'fliplr_flipud': np.flipud(np.fliplr(inp2)),
            'fliplr_rot90': np.rot90(np.fliplr(inp2), 1),
            'fliplr_rot270': np.rot90(np.fliplr(inp2), 3),
        }
        for i in range(3):
            for j in range(3):
                cell = out2[i*rows2:(i+1)*rows2, j*cols2:(j+1)*cols2]
                v2 = variants2.get(pattern[i][j])
                if v2 is None or not np.array_equal(cell, v2):
                    return None
    
    return pattern
 
def solve_tile_3x3(training_sets, test_input):
    pattern = detect_tile_3x3(training_sets)
    if pattern is None:
        return None
    rows, cols = test_input.shape
    inp = test_input
    variants = {
        'orig': inp,
        'fliplr': np.fliplr(inp),
        'flipud': np.flipud(inp),
        'rot90': np.rot90(inp, 1),
        'rot180': np.rot90(inp, 2),
        'rot270': np.rot90(inp, 3),
        'fliplr_flipud': np.flipud(np.fliplr(inp)),
        'fliplr_rot90': np.rot90(np.fliplr(inp), 1),
        'fliplr_rot270': np.rot90(np.fliplr(inp), 3),
    }
    result = np.zeros((rows * 3, cols * 3), dtype=test_input.dtype)
    for i in range(3):
        for j in range(3):
            v = variants.get(pattern[i][j])
            if v is None:
                return None
            result[i*rows:(i+1)*rows, j*cols:(j+1)*cols] = v
    return result


# solves problems for drawing a line between markers at the edges of a grid
def learn_path_mapping(training_sets):
    mapping = {}

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        # --- Step 1: detect marker color dynamically ---
        vals, counts = np.unique(inp, return_counts=True)
        candidates = [v for v, c in zip(vals, counts) if c == 2 and v != 0]

        if len(candidates) != 1:
            return None

        marker_color = candidates[0]
        markers = list(zip(*np.where(inp == marker_color)))
        # --- Step 2: detect new color from output ---
        in_colors = set(np.unique(inp))
        out_colors = set(np.unique(out))

        new_colors = list(out_colors - in_colors)
        if len(new_colors) != 1:
            return None

        new_color = new_colors[0]

        (r1, c1), (r2, c2) = markers

        # Bresenham path (same as before)
        dr = abs(r2 - r1)
        dc = abs(c2 - c1)
        sr = 1 if r2 > r1 else -1
        sc = 1 if c2 > c1 else -1

        r, c = r1, c1
        err = dr - dc

        while True:
            in_val = int(inp[r, c])
            out_val = int(out[r, c])

            # --- Step 3: enforce rule instead of memorizing ---
            if in_val == marker_color:
                expected = marker_color
            elif in_val == 0:
                expected = marker_color
            else:
                expected = new_color

            if out_val != expected:
                return None

            if r == r2 and c == c2:
                break

            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                r += sr
            if e2 < dr:
                err += dr
                c += sc

    return {
    "marker_color": marker_color,
    "new_color": new_color
}

def detect_path_value_mapping(training_sets):
    learned = None

    for arcset in training_sets:
        rule = learn_path_mapping([arcset])
        if rule is None:
            return None

        if learned is None:
            learned = rule
        else:
            if learned != rule:
                return None

    return learned

def solve_path_value_mapping(training_sets, test_input):
    rule = detect_path_value_mapping(training_sets)
    if rule is None:
        return None

    marker_color = rule["marker_color"]
    new_color = rule["new_color"]

    result = test_input.copy()

    markers = list(zip(*np.where(test_input == marker_color)))
    if len(markers) != 2:
        return None

    (r1, c1), (r2, c2) = markers

    # Bresenham again
    dr = abs(r2 - r1)
    dc = abs(c2 - c1)
    sr = 1 if r2 > r1 else -1
    sc = 1 if c2 > c1 else -1

    r, c = r1, c1
    err = dr - dc

    while True:
        val = int(test_input[r, c])

        if val == 0:
            result[r, c] = marker_color
        elif val != marker_color:
            result[r, c] = new_color

        if r == r2 and c == c2:
            break

        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc

    return result


# finds grid with pluses and connects them by their edges
def detect_plus_arm_connections(training_sets):
    """
    Detects the 'plus arms connect with straight lines' pattern.
    """

    def find_pluses(grid):
        rows, cols = grid.shape
        pluses = []

        for r in range(1, rows - 1):
            for c in range(1, cols - 1):
                color = grid[r-1, c]
                if (
                    color != 0 and
                    grid[r+1, c] == color and
                    grid[r, c-1] == color and
                    grid[r, c+1] == color and
                    grid[r, c] == 0
                ):
                    pluses.append((r, c))
        return pluses

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return None

        pluses = find_pluses(inp)
        if len(pluses) < 2:
            return None

        # Output must introduce a new color (lines)
        in_colors = set(np.unique(inp)) - {0}
        out_colors = set(np.unique(out)) - {0}

        if len(out_colors - in_colors) != 1:
            return None

        # Weak structural check: output must have more nonzero pixels
        # if np.sum(out != 0) <= np.sum(inp != 0):
        #     return None
        # Ensure at least one valid connection exists
        def has_valid_connection(grid, pluses):
            rows, cols = grid.shape

            # Collect all arm positions
            arm_positions = set()
            for (r, c) in pluses:
                arms = [
                    (r-1, c), (r+1, c),
                    (r, c-1), (r, c+1)
                ]
                arm_positions.update(arms)

            # Check for at least one valid connection
            for (center_r, center_c) in pluses:
                arms = [
                    (center_r-1, center_c),
                    (center_r+1, center_c),
                    (center_r, center_c-1),
                    (center_r, center_c+1)
                ]

                for (r, c) in arms:
                    dr = r - center_r
                    dc = c - center_c

                    nr, nc = r + dr, c + dc

                    while 0 <= nr < rows and 0 <= nc < cols:
                        if grid[nr][nc] != 0:
                            if (nr, nc) in arm_positions:
                                return True  
                        nr += dr
                        nc += dc

            return False

    return True

def solve_plus_arm_connections(training_sets, test_input):
    if not detect_plus_arm_connections(training_sets):
        return None

    import copy
    grid = test_input
    out = copy.deepcopy(grid)

    rows, cols = grid.shape

    # --- Find pluses ---
    pluses = []
    arm_positions = set()

    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            color = grid[r-1, c]
            if (
                color != 0 and
                grid[r+1, c] == color and
                grid[r, c-1] == color and
                grid[r, c+1] == color and
                grid[r, c] == 0
            ):
                arms = [
                    (r-1, c), (r+1, c),
                    (r, c-1), (r, c+1)
                ]
                pluses.append((r, c, arms))
                arm_positions.update(arms)

    # --- Determine line color from training ---
    line_color = None
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out_train = arcset.get_output_data().data()
        in_colors = set(np.unique(inp)) - {0}
        out_colors = set(np.unique(out_train)) - {0}
        diff = out_colors - in_colors
        if diff:
            line_color = list(diff)[0]
            break

    if line_color is None:
        line_color = 1  # fallback

    directions = [(-1,0),(1,0),(0,-1),(0,1)]

    # --- Raycast from each arm ---
    for center_r, center_c, arms in pluses:
        for (r, c) in arms:

            dr = r - center_r
            dc = c - center_c

            nr, nc = r + dr, c + dc
            path = []

            while 0 <= nr < rows and 0 <= nc < cols:

                # STOP if hitting anything non-zero that is NOT an arm
                if grid[nr][nc] != 0:
                    if (nr, nc) in arm_positions:
                        # valid connection
                        for pr, pc in path:
                            if out[pr][pc] == 0:
                                out[pr][pc] = line_color
                    break

                path.append((nr, nc))
                nr += dr
                nc += dc

    return out

def detect_diamond_parity(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        # must be single row
        if inp.shape[0] != 1:
            return None

        row = inp[0]

        # exactly one nonzero
        nonzero = [v for v in row if v != 0]
        if len(nonzero) != 1:
            return None

        # output must be square
        N = len(row)
        if out.shape != (N, N):
            return None

    return True

def solve_diamond_parity(training_sets, test_input):
    if not detect_diamond_parity(training_sets):
        return None

    if test_input.shape[0] != 1:
        return None

    row = test_input[0]
    N = len(row)

    nonzero_positions = [i for i, v in enumerate(row) if v != 0]
    if len(nonzero_positions) != 1:
        return None

    c0 = nonzero_positions[0]
    main_color = row[c0]

    # infer inner color
    arcset = training_sets[0]
    out = arcset.get_output_data().data()

    colors = set(np.unique(out))
    colors.discard(0)
    colors.discard(main_color)

    if not colors:
        return None

    inner_color = list(colors)[0]

    result = np.zeros((N, N), dtype=test_input.dtype)

    for r in range(N):
        for c in range(N):
            d = abs(c - c0)

            if d == r:
                result[r, c] = main_color

            elif d < r:
                if (r - d) % 2 == 0 and (c - r) % 4 == c0 % 4:
                    result[r, c] = inner_color

    return result

def generate_object_programs(training_sets):
    programs = []

    mapping = detect_color_mapping(training_sets)

    # ===== EXISTING =====
    programs.append([
        SelectLargestObjectOp(),
        CropOp()
    ])

    if mapping:
        programs.append([
            SelectLargestObjectOp(),
            CropOp(),
            ColorMapOp(mapping)
        ])

    for k in [1, 2, 3]:
        programs.append([
            MapObjectsOp(RotateOp(k))
        ])

    programs.append([
        SelectSmallestObjectOp(),
        CropOp()
    ])

    programs.append([
        StackObjectsOp()
    ])

    programs.append([
        MapObjectsOp(CropOp())
    ])

    programs.append([
        MapObjectsOp(RotateOp(1)),
        MapObjectsOp(CropOp())
    ])

    programs.append([
        RecolorLargestLoopOp()
    ])

    programs.append([
        MapObjectsOp(DiagonalExpandOp())
    ])

    programs.append([
        DiagonalTailOp()
    ])

    programs.append([
        RecolorAllLoopsOp()
    ])

    programs.append([
        RecolorClosedLoopsByColorOp()
    ])
    
    # ===== NEW PROGRAMS (THIS IS THE REAL FIX) =====

    # Problem 22eb0ac0
    programs.append([
        FillRowIfSameEndsOp()
    ])

    # Problem 25d487eb
    programs.append([
        DrawLineFromPixelOp("horizontal")
    ])
    programs.append([
        DrawLineFromPixelOp("vertical")
    ])

    # Problem 3428a4f5
    programs.append([
        CompareHalvesCustomOp()
    ])

    # ===== AUTO-GENERATED COMPOSITIONS (DEPTH 2) =====
    new_programs = []

    for op1 in programs:
        for op2 in programs:
            new_programs.append(op1 + op2)

    programs.extend(new_programs)
    return programs

def learn_pairwise_mapping(training_sets):
    mapping = {}

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        # Skip incompatible examples
        if inp.shape != out.shape:
            continue

        rows, cols = inp.shape

        for r in range(rows):
            for c in range(cols):
                key = inp[r, c]

                if key in mapping:
                    if mapping[key] != out[r, c]:
                        return None
                else:
                    mapping[key] = out[r, c]

    return mapping if mapping else None

def apply_learned_mapping(grid, mapping):
    result = grid.copy()

    for k, v in mapping.items():
        result[grid == k] = v

    return result

def fill_between(row):
    nonzeros = [i for i, v in enumerate(row) if v != 0]

    if len(nonzeros) >= 2:
        left, right = nonzeros[0], nonzeros[-1]
        if row[left] == row[right]:
            new_row = row.copy()
            new_row[left:right+1] = row[left]
            return new_row

    return row

def detect_macro_block_expansion(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return None

        rows, cols = inp.shape

        # must be divisible by 3 (strong signal)
        if rows % 3 != 0 or cols % 3 != 0:
            return None

        # check output is only 0 and 1
        if not set(np.unique(out)).issubset({0, 1}):
            return None

    return {"block_size": 3, "fill_color": 1}

def detect_minority_mask_recolor(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        # must be same shape
        if inp.shape != out.shape:
            return None

        in_vals = [v for v in np.unique(inp) if v != 0]
        if len(in_vals) != 2:
            return None

        out_vals = np.unique(out)

        # output must be binary-like: 0 + one color
        nonzero_out = [v for v in out_vals if v != 0]
        if len(nonzero_out) != 1:
            return None

        target_color = nonzero_out[0]

        # check: output mask matches EXACTLY one of input colors
        mask = (out == target_color)

        matches_any = False
        for c in in_vals:
            if np.array_equal(mask, inp == c):
                matches_any = True
                break

        if not matches_any:
            return None

    return True


def infer_mask_color(training_sets):
    mask_colors = []

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        in_colors = [c for c in np.unique(inp) if c != 0]
        out_color = [c for c in np.unique(out) if c != 0]

        if len(in_colors) != 2 or len(out_color) != 1:
            return None

        out_color = out_color[0]

        # find which input color matches output mask
        for c in in_colors:
            if np.array_equal(inp == c, out != 0):
                mask_colors.append(c)
                break
        else:
            return None

    # all training examples must agree
    if len(set(mask_colors)) != 1:
        return None

    return mask_colors[0]

def hollow_out_rectangles(grid):
    #for each object found from find_objects, find the min/max rows and columns for the rectangles
    #for each r and c where it is in between min and max(for column/row), then convert that pixel to 0
    #this hollows out every other pixel in the rectangle other than min/max rows/columns
    result = grid.copy()
    objects = find_objects(grid)
    for obj in objects:
        rows_o = [r for r, c in obj]
        cols_o = [c for r, c in obj]
        rmin, rmax = min(rows_o), max(rows_o)
        cmin, cmax = min(cols_o), max(cols_o)
        for r, c in obj:
            if rmin < r < rmax and cmin < c < cmax:
                result[r, c] = 0
    return result
def detect_hollow_rectangle(training_sets):
    # scans every training input/output, checks if the hollowed out versions of the training input matches the training output
    #if so, then return true
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        if inp.shape != out.shape:
            return False
        expected = hollow_out_rectangles(inp)
        if not np.array_equal(expected, out):
            return False
    return True
def solve_hollow_rectangle(training_sets, test_input):
    if not detect_hollow_rectangle(training_sets):
        return None
    return hollow_out_rectangles(test_input)

def apply_gravity_to_wall(grid):
    rows, cols = grid.shape
    result = np.zeros_like(grid)
    top_vals = set(int(v) for v in grid[0, 1:cols-1] if v != 0)
    bottom_vals = set(int(v) for v in grid[rows-1, 1:cols-1] if v != 0)
    left_vals = set(int(v) for v in grid[1:rows-1, 0] if v != 0)
    right_vals = set(int(v) for v in grid[1:rows-1, cols-1] if v != 0)
    if len(top_vals) != 1 or len(bottom_vals) != 1 or len(left_vals) != 1 or len(right_vals) != 1:
        return None
    top_color = top_vals.pop()
    bottom_color = bottom_vals.pop()
    left_color = left_vals.pop()
    right_color = right_vals.pop()
    result[0, :] = grid[0, :]
    result[rows-1, :] = grid[rows-1, :]
    result[1:rows-1, 0] = grid[1:rows-1, 0]
    result[1:rows-1, cols-1] = grid[1:rows-1, cols-1]
    wall_map = {
        left_color: ("left", 1),
        right_color: ("right", cols - 2),
        top_color: ("top", 1),
        bottom_color: ("bottom", rows - 2),
    }
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            color = int(grid[r, c])
            if color == 0:
                continue
            if color not in wall_map:
                continue
            direction, idx = wall_map[color]
            if direction == "left":
                result[r, idx] = color
            elif direction == "right":
                result[r, idx] = color
            elif direction == "top":
                result[idx, c] = color
            elif direction == "bottom":
                result[idx, c] = color
    return result
def detect_gravity_to_wall(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()
        if inp.shape != out.shape:
            return False
        expected = apply_gravity_to_wall(inp)
        if expected is None:
            return False
        if not np.array_equal(expected, out):
            return False
    return True
# solver for d687bc17 problem(solves training, not testing yet)
def solve_gravity_to_wall(training_sets, test_input):
    if not detect_gravity_to_wall(training_sets):
        return None
    return apply_gravity_to_wall(test_input)

def detect_anchor_interior_extraction(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()

        vals, counts = np.unique(inp, return_counts=True)
        nonzero = [(v, c) for v, c in zip(vals, counts) if v != 0]

        # must have a color appearing exactly 4 times
        if not any(c == 4 for _, c in nonzero):
            return False

    return True

def solve_anchor_interior_extraction(training_sets, test_input):
    grid = test_input

    vals, counts = np.unique(grid, return_counts=True)
    nonzero = [(v, c) for v, c in zip(vals, counts) if v != 0]

    if len(nonzero) < 1:
        return None

    # --- find anchor color (exactly 4 pixels) ---
    anchor_candidates = [v for v, c in nonzero if c == 4]
    if len(anchor_candidates) != 1:
        return None

    anchor_color = anchor_candidates[0]

    # --- get anchor coordinates ---
    coords = np.argwhere(grid == anchor_color)
    rows = coords[:, 0]
    cols = coords[:, 1]

    rmin, rmax = rows.min(), rows.max()
    cmin, cmax = cols.min(), cols.max()

    # must form a box with interior
    if rmax - rmin < 2 or cmax - cmin < 2:
        return None

    # --- extract interior ---
    interior = grid[rmin+1:rmax, cmin+1:cmax]

    # --- build output ---
    result = np.zeros_like(interior)

    # copy shape but recolor EVERYTHING nonzero → anchor_color
    result[interior != 0] = anchor_color

    return result

def detect_two_object_diagonal_tails(training_sets):
    for arcset in training_sets:
        grid = arcset.get_input_data().data()
        objects = find_objects(grid)

        if len(objects) != 2:
            return False

    return True

def solve_two_object_diagonal_tails(training_sets, test_input):
    grid = test_input.copy()
    rows, cols = grid.shape

    objects = find_objects(grid)
    if len(objects) != 2:
        return None

    # sort objects top → bottom
    objects_sorted = sorted(objects, key=lambda obj: min(r for r, c in obj))

    result = grid.copy()

    # top object → up-left, bottom object → down-right
    directions = [(-1, -1), (+1, +1)]

    for obj, (dr, dc) in zip(objects_sorted, directions):
        color = grid[obj[0][0], obj[0][1]]

        min_r = min(r for r, c in obj)
        max_r = max(r for r, c in obj)
        min_c = min(c for r, c in obj)
        max_c = max(c for r, c in obj)

        # correct anchor corner
        if dr == -1 and dc == -1:
            r, c = min_r, min_c   # top-left
        elif dr == +1 and dc == +1:
            r, c = max_r, max_c   # bottom-right
        else:
            return None

        # step outward
        r += dr
        c += dc

        while 0 <= r < rows and 0 <= c < cols:
            if result[r, c] != 0:
                break
            result[r, c] = color
            r += dr
            c += dc

    return result


def detect_frame_blocks(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return False

        pts = [(r, c, inp[r, c])
               for r in range(inp.shape[0])
               for c in range(inp.shape[1])
               if inp[r, c] != 0]

        # must be exactly 4 points
        if len(pts) != 4:
            return False

        ys = sorted({r for r, _, _ in pts})
        xs = sorted({c for _, c, _ in pts})

        if len(ys) != 2 or len(xs) != 2:
            return False

        y1, y2 = ys
        x1, x2 = xs

        by_pos = {(r, c): col for r, c, col in pts}

        corners = [(y1, x1), (y1, x2), (y2, x1), (y2, x2)]
        if any(p not in by_pos for p in corners):
            return False

        c_tl = by_pos[(y1, x1)]
        c_tr = by_pos[(y1, x2)]
        c_bl = by_pos[(y2, x1)]
        c_br = by_pos[(y2, x2)]

        # diagonal symmetry
        if not (c_tl == c_br and c_tr == c_bl and c_tl != c_tr):
            return False

    return True

def solve_frame_blocks(training_sets, test_input):
    import numpy as np

    grid = np.array(test_input)
    h, w = grid.shape

    pts = [(r, c, grid[r, c])
           for r in range(h)
           for c in range(w)
           if grid[r, c] != 0]

    if len(pts) != 4:
        return None

    ys = sorted({r for r, _, _ in pts})
    xs = sorted({c for _, c, _ in pts})

    if len(ys) != 2 or len(xs) != 2:
        return None

    y1, y2 = ys
    x1, x2 = xs

    by_pos = {(r, c): col for r, c, col in pts}

    corners = [(y1, x1), (y1, x2), (y2, x1), (y2, x2)]
    if any(p not in by_pos for p in corners):
        return None

    c_tl = by_pos[(y1, x1)]
    c_tr = by_pos[(y1, x2)]
    c_bl = by_pos[(y2, x1)]
    c_br = by_pos[(y2, x2)]

    if not (c_tl == c_br and c_tr == c_bl and c_tl != c_tr):
        return None

    # must have room
    if y1 - 1 < 0 or y2 + 1 >= h or x1 - 1 < 0 or x2 + 1 >= w:
        return None

    if y2 - y1 < 4 or x2 - x1 < 4:
        return None

    out = grid.copy()

    other = {c_tl: c_tr, c_tr: c_tl}

    # --- draw 3x3 blocks ---
    for r, c, col in pts:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                out[rr, cc] = col if (dr == 0 and dc == 0) else other[col]

    # --- connectors ---
    MARK = 5
    OFFSETS = (1, 3)

    # horizontal edges
    for y in (y1, y2):
        for off in OFFSETS:
            a = x1 + 1 + off
            if a < x2 - 1:
                out[y, a] = MARK

            b = x2 - 1 - off
            if b > x1 + 1:
                out[y, b] = MARK

    # vertical edges
    for x in (x1, x2):
        for off in OFFSETS:
            a = y1 + 1 + off
            if a < y2 - 1:
                out[a, x] = MARK

            b = y2 - 1 - off
            if b > y1 + 1:
                out[b, x] = MARK

    return out

def is_closed_loop(grid, obj):
    rows, cols = grid.shape

    mask = np.zeros_like(grid, dtype=bool)
    for r, c in obj:
        mask[r, c] = True

    visited = np.zeros_like(grid, dtype=bool)
    from collections import deque
    q = deque()

    # Flood fill from borders (non-object cells)
    for r in range(rows):
        for c in range(cols):
            if (r in [0, rows-1] or c in [0, cols-1]) and not mask[r, c]:
                visited[r, c] = True
                q.append((r, c))

    while q:
        r, c = q.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if not visited[nr, nc] and not mask[nr, nc]:
                    visited[nr, nc] = True
                    q.append((nr, nc))

    # If any non-object cell is unreachable → enclosed
    for r in range(rows):
        for c in range(cols):
            if not mask[r, c] and not visited[r, c]:
                return True

    return False

def detect_closed_loop_recolor(training_sets):
    import numpy as np

    color_map = {}

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        # Must change
        if np.array_equal(inp, out):
            return None

        vals, counts = np.unique(inp, return_counts=True)
        if len(vals) < 2:
            return None

        bg_color = vals[np.argmax(counts)]
        obj_colors = [v for v in vals if v != bg_color]

        # EXACTLY one object color
        if len(obj_colors) != 1:
            return None

        obj_color = obj_colors[0]

        # Must introduce exactly one new color
        in_colors = set(np.unique(inp))
        out_colors = set(np.unique(out))
        new_colors = out_colors - in_colors

        if len(new_colors) != 1:
            return None

        new_color = list(new_colors)[0]

        # Must be consistent mapping
        if obj_color in color_map and color_map[obj_color] != new_color:
            return None

        color_map[obj_color] = new_color

        # --- CRITICAL: ensure at least one closed loop exists ---
        objects = find_objects((inp == obj_color).astype(int))

        if not any(is_closed_loop(inp, obj) for obj in objects):
            return None

    return color_map

def learn_color_map(training_sets):
    import numpy as np

    color_map = {}

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        vals, counts = np.unique(inp, return_counts=True)
        bg_color = vals[np.argmax(counts)]
        obj_colors = [v for v in vals if v != bg_color]

        if len(obj_colors) != 1:
            return None

        obj_color = obj_colors[0]

        # find what color replaced it
        in_colors = set(np.unique(inp))
        out_colors = set(np.unique(out))

        new_colors = out_colors - in_colors

        if len(new_colors) != 1:
            return None

        new_color = list(new_colors)[0]

        if obj_color in color_map and color_map[obj_color] != new_color:
            return None

        color_map[obj_color] = new_color

    return color_map

def solve_closed_loops(training_sets, test_input):
    import numpy as np

    color_map = learn_color_map(training_sets)
    if color_map is None:
        return None

    result = test_input.copy()

    # determine object color from learned map
    obj_color = list(color_map.keys())[0]
    new_color = color_map[obj_color]

    # get connected components
    objects = find_objects((test_input == obj_color).astype(int))

    for obj in objects:
        if is_closed_loop(test_input, obj):
            for r, c in obj:
                result[r, c] = new_color

    return result

#solves 
def detect_two_dividers_three_segments(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()

        divider_cols = [
            c for c in range(inp.shape[1])
            if np.all(inp[:, c] == 2)
        ]

        if len(divider_cols) != 2:
            return False

        c1, c2 = divider_cols

        left_w = c1
        mid_w = c2 - c1 - 1
        right_w = inp.shape[1] - c2 - 1

        if not (left_w == mid_w == right_w):
            return False

    return True

def solve_two_dividers_three_segments(training_sets, test_input):
    inp = test_input

    # find divider columns
    divider_cols = [
        c for c in range(inp.shape[1])
        if np.all(inp[:, c] == 2)
    ]

    if len(divider_cols) != 2:
        return None

    c1, c2 = divider_cols

    left = inp[:, :c1]
    mid = inp[:, c1 + 1:c2]
    right = inp[:, c2 + 1:]

    h, w = left.shape
    out = np.zeros((h, w), dtype=inp.dtype)

    for r in range(h):
        for c in range(w):
            vals = [left[r, c], mid[r, c], right[r, c]]

            # remove zeros if possible
            nonzero = [v for v in vals if v != 0]

            if nonzero:
                candidates = nonzero
            else:
                candidates = vals

            # count frequencies
            counts = {}
            for v in candidates:
                counts[v] = counts.get(v, 0) + 1

            max_count = max(counts.values())

            # all with max frequency
            best = [v for v in candidates if counts[v] == max_count]

            # tie-break: LEFT > MID > RIGHT
            for v in [left[r, c], mid[r, c], right[r, c]]:
                if v in best:
                    out[r, c] = v
                    break

    return out

def detect_cyan_contains_red_mirror(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        # Must contain cyan and red
        if 8 not in inp or 2 not in inp:
            return False

        cyan_mask = (inp == 8)
        objects = find_objects(cyan_mask.astype(int))

        found_valid = False

        for obj in objects:
            coords = obj  # FIXED

            rs = [r for r, c in coords]
            cs = [c for r, c in coords]

            rmin, rmax = min(rs), max(rs)
            cmin, cmax = min(cs), max(cs)

            sub_inp = inp[rmin:rmax+1, cmin:cmax+1]
            sub_out = out[rmin:rmax+1, cmin:cmax+1]

            if np.any(sub_inp == 2):
                if np.sum(sub_out == 2) >= np.sum(sub_inp == 2):
                    found_valid = True

        if not found_valid:
            return False

    return True

def solve_cyan_red_mirror(inp):
    grid = np.array(inp)
    out = grid.copy()

    cyan_mask = (grid == 8)
    objects = find_objects(cyan_mask.astype(int))

    for obj in objects:
        coords = obj  # FIXED

        rs = [r for r, c in coords]
        cs = [c for r, c in coords]

        rmin, rmax = min(rs), max(rs)
        cmin, cmax = min(cs), max(cs)

        sub = grid[rmin:rmax+1, cmin:cmax+1]

        red_positions = np.argwhere(sub == 2)
        if len(red_positions) == 0:
            continue

        h, w = sub.shape

        cyan_sub = (sub == 8)
        cyan_coords = np.argwhere(cyan_sub)

        center_r = np.mean([r for r, c in cyan_coords])
        center_c = np.mean([c for r, c in cyan_coords])

        def reflect_point(r, c, mode):
            if mode == "vert":
                rr = r
                cc = int(round(2 * center_c - c))
            else:
                rr = int(round(2 * center_r - r))
                cc = c
            return rr, cc

        def apply_reflection(pixels, mode):
            new_pixels = set((r, c) for r, c in pixels)

            for r, c in pixels:
                rr, cc = reflect_point(r, c, mode)

                if 0 <= rr < h and 0 <= cc < w:
                    if not cyan_sub[rr, cc]:
                        new_pixels.add((rr, cc))

            return new_pixels


        def symmetry_score(pixels, mode):
            score = 0

            for r, c in pixels:
                rr, cc = reflect_point(r, c, mode)

                if not (0 <= rr < h and 0 <= cc < w):
                    continue

                if cyan_sub[rr, cc]:
                    continue

                if (rr, cc) in pixels:
                    score += 2
                else:
                    score += 1

            return score


        # simulate both outcomes
        vert_pixels = apply_reflection(red_positions, "vert")
        horiz_pixels = apply_reflection(red_positions, "horiz")

        # score based on symmetry completeness
        score_vert = symmetry_score(vert_pixels, "vert")
        score_horiz = symmetry_score(horiz_pixels, "horiz")

        chosen_pixels = vert_pixels if score_vert >= score_horiz else horiz_pixels

        for r, c in chosen_pixels:
            if 0 <= r < h and 0 <= c < w:
                if sub[r, c] != 8:
                    out[rmin + r, cmin + c] = 2

    return out

def detect_tile_propagation(training_sets):
    import numpy as np

    for arcset in training_sets:
        grid = arcset.get_input_data().data()
        h, w = grid.shape

        colors = np.unique(grid)
        sep_candidates = []

        for c in colors:
            if c == 0:
                continue
            full_rows = any(np.all(grid[r] == c) for r in range(h))
            full_cols = any(np.all(grid[:, col] == c) for col in range(w))
            if full_rows and full_cols:
                sep_candidates.append(c)

        if not sep_candidates:
            return False

        sep = sep_candidates[0]

        row_lines = [r for r in range(h) if np.all(grid[r] == sep)]
        col_lines = [c for c in range(w) if np.all(grid[:, c] == sep)]

        if len(row_lines) < 1 or len(col_lines) < 1:
            return False

        row_splits = [0] + [r + 1 for r in row_lines] + [h]
        col_splits = [0] + [c + 1 for c in col_lines] + [w]

        tiles = []
        for i in range(len(row_splits) - 1):
            for j in range(len(col_splits) - 1):
                r0, r1 = row_splits[i], row_splits[i + 1]
                c0, c1 = col_splits[j], col_splits[j + 1]
                tile = grid[r0:r1, c0:c1]
                tiles.append(tile)

        first = tiles[0]
        if all(np.array_equal(first, t) for t in tiles):
            return False

    return True


def solve_tile_propagation_task(test_input):
    pred = solve_tile_propagation(test_input)
    if pred is None:
        return None
    return [pred]


def solve_tile_propagation(grid):
    import numpy as np

    h, w = grid.shape

    # 1. Find separator color
    colors = np.unique(grid)
    sep_color = None
    for c in colors:
        if c == 0:
            continue
        full_rows = any(np.all(grid[r] == c) for r in range(h))
        full_cols = any(np.all(grid[:, c_] == c) for c_ in range(w))
        if full_rows and full_cols:
            sep_color = c
            break

    if sep_color is None:
        return None

    # 2. Find separator lines and splits
    row_lines = [r for r in range(h) if np.all(grid[r] == sep_color)]
    col_lines = [c for c in range(w) if np.all(grid[:, c] == sep_color)]

    row_splits = [0] + [r + 1 for r in row_lines] + [h]
    col_splits = [0] + [c + 1 for c in col_lines] + [w]

    num_rb = len(row_splits) - 1
    num_cb = len(col_splits) - 1

    def get_tile(arr, i, j):
        r0, r1 = row_splits[i], row_splits[i+1]
        c0, c1 = col_splits[j], col_splits[j+1]
        return arr[r0:r1, c0:c1]

    def interior_mask(tile):
        """Returns which rows and cols are NOT pure separator lines."""
        row_ok = [not np.all(tile[r] == sep_color) for r in range(tile.shape[0])]
        col_ok = [not np.all(tile[:, c] == sep_color) for c in range(tile.shape[1])]
        return row_ok, col_ok

    tiles = [[get_tile(grid, i, j).copy() for j in range(num_cb)] for i in range(num_rb)]
    out_tiles = [[tiles[i][j].copy() for j in range(num_cb)] for i in range(num_rb)]

    non_sep_colors = [c for c in colors if c != 0 and c != sep_color]

    for color in non_sep_colors:
        sources = set()
        for i in range(num_rb):
            for j in range(num_cb):
                if np.any(tiles[i][j] == color):
                    sources.add((i, j))

        if not sources:
            continue

        min_i = min(i for i, j in sources)
        max_i = max(i for i, j in sources)
        min_j = min(j for i, j in sources)
        max_j = max(j for i, j in sources)

        # Propagate within bounding box, one step at a time from adjacent sources.
        # Loop until stable to handle chains (A has color -> fills B -> B fills C).
        changed = True
        current_sources = set(sources)
        while changed:
            changed = False
            for ti in range(min_i, max_i + 1):
                for tj in range(min_j, max_j + 1):
                    if (ti, tj) in current_sources:
                        continue

                    # Find a directly adjacent source tile and the flip axis
                    adj = None
                    flip_axis = None

                    if tj - 1 >= 0 and (ti, tj-1) in current_sources:
                        adj, flip_axis = (ti, tj-1), 1   # h-flip
                    elif tj + 1 < num_cb and (ti, tj+1) in current_sources:
                        adj, flip_axis = (ti, tj+1), 1   # h-flip
                    elif ti - 1 >= 0 and (ti-1, tj) in current_sources:
                        adj, flip_axis = (ti-1, tj), 0   # v-flip
                    elif ti + 1 < num_rb and (ti+1, tj) in current_sources:
                        adj, flip_axis = (ti+1, tj), 0   # v-flip

                    if adj is None:
                        continue

                    src_tile = tiles[adj[0]][adj[1]]
                    dst_tile = out_tiles[ti][tj]

                    src_row_ok, src_col_ok = interior_mask(src_tile)
                    dst_row_ok, dst_col_ok = interior_mask(dst_tile)

                    src_rows = [r for r, ok in enumerate(src_row_ok) if ok]
                    src_cols = [c for c, ok in enumerate(src_col_ok) if ok]
                    dst_rows = [r for r, ok in enumerate(dst_row_ok) if ok]
                    dst_cols = [c for c, ok in enumerate(dst_col_ok) if ok]

                    if len(src_rows) != len(dst_rows) or len(src_cols) != len(dst_cols):
                        continue

                    src_interior = src_tile[np.ix_(src_rows, src_cols)]
                    src_mask = (src_interior == color)
                    reflected = np.flip(src_mask, axis=flip_axis)

                    dst_interior = dst_tile[np.ix_(dst_rows, dst_cols)]
                    empty = (dst_interior == 0)
                    dst_interior[reflected & empty] = color
                    for ri, r in enumerate(dst_rows):
                        for ci, c in enumerate(dst_cols):
                            dst_tile[r, c] = dst_interior[ri, ci]

                    current_sources.add((ti, tj))
                    changed = True

    # 4. Reconstruct grid
    out = grid.copy()
    for i in range(num_rb):
        r0, r1 = row_splits[i], row_splits[i+1]
        for j in range(num_cb):
            c0, c1 = col_splits[j], col_splits[j+1]
            out[r0:r1, c0:c1] = out_tiles[i][j]

    return out

def is_staircase_output(grid):
    import numpy as np

    prev_len = -1

    for row in grid:
        nonzero = [v for v in row if v != 0]

        if not nonzero:
            return False

        # must be single color per row
        if len(set(nonzero)) != 1:
            return False

        # must be left-aligned
        if any(v != 0 for v in row[len(nonzero):]):
            return False

        # lengths must increase or stay same
        if len(nonzero) < prev_len:
            return False

        prev_len = len(nonzero)

    return True

def detect_square_grid_staircase(training_sets):
    import numpy as np

    def is_full_line(arr):
        return len(np.unique(arr)) == 1 and arr[0] != 0

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        rows, cols = inp.shape

        # check grid lines exist
        row_lines = sum(1 for r in range(rows) if is_full_line(inp[r]))
        col_lines = sum(1 for c in range(cols) if is_full_line(inp[:, c]))

        if row_lines < 2 or col_lines < 2:
            return False

        # KEY: output must be staircase (as to not be confused with another detector for another problem)
        if not is_staircase_output(out):
            return False

    return True

def solve_square_grid_staircase(test_input):
    import numpy as np

    grid = test_input.copy()
    rows, cols = grid.shape

    def is_full_line(arr):
        return len(np.unique(arr)) == 1 and arr[0] != 0

    # detect grid color
    line_colors = []

    for r in range(rows):
        if is_full_line(grid[r]):
            line_colors.append(grid[r, 0])

    for c in range(cols):
        if is_full_line(grid[:, c]):
            line_colors.append(grid[0, c])

    if not line_colors:
        return None

    grid_color = max(set(line_colors), key=line_colors.count)

    # find grid lines
    row_lines = [r for r in range(rows) if np.all(grid[r] == grid_color)]
    col_lines = [c for c in range(cols) if np.all(grid[:, c] == grid_color)]

    if len(row_lines) < 3 or len(col_lines) < 3:
        return None

    color_counts = {}

    # 🔥 scan entire grid for 2x2 blocks (simpler & more robust)
    for r in range(rows - 1):
        for c in range(cols - 1):
            block = grid[r:r+2, c:c+2]

            vals = block.flatten()

            # ignore grid color and zeros
            if any(v == 0 or v == grid_color for v in vals):
                continue

            # check if all same color
            if len(set(vals)) == 1:
                color = vals[0]
                color_counts[color] = color_counts.get(color, 0) + 1

    if not color_counts:
        return None

    # sort by frequency ASCENDING
    sorted_colors = sorted(color_counts.items(), key=lambda x: x[1])

    height = len(sorted_colors)
    width = max(count for _, count in sorted_colors)

    result = np.zeros((height, width), dtype=test_input.dtype)

    for r, (color, count) in enumerate(sorted_colors):
        result[r, :count] = color

    return result


def detect_4b6b68e5(training_sets):
    import numpy as np

    if not training_sets:
        return False

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return False

        pred = solve_4b6b68e5(inp)

        if pred is None or not np.array_equal(pred, out):
            return False

    return True

def solve_4b6b68e5(grid):
    import numpy as np
    from collections import deque, Counter

    h, w = grid.shape
    out = grid.copy()

    visited = np.zeros((h, w), dtype=bool)

    def flood(r, c):
        color = grid[r,c]
        q = deque([(r,c)])
        comp = []
        visited[r,c] = True
        while q:
            x,y = q.popleft()
            comp.append((x,y))
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx,ny = x+dx, y+dy
                if 0<=nx<h and 0<=ny<w and not visited[nx,ny] and grid[nx,ny]==color:
                    visited[nx,ny] = True
                    q.append((nx,ny))
        return comp

    # Get components
    blobs = []
    for i in range(h):
        for j in range(w):
            if grid[i,j] != 0 and not visited[i,j]:
                blobs.append(flood(i,j))

    # Remove noise
    for blob in blobs:
        if len(blob) == 1:
            r,c = blob[0]
            out[r,c] = 0

    working = out.copy()

    # GLOBAL WALLS
    walls = {(r,c) for r in range(h) for c in range(w) if working[r,c] != 0}

    # GLOBAL OUTSIDE
    reachable = set()
    stack = []

    for r in range(h):
        for c in range(w):
            if r in (0,h-1) or c in (0,w-1):
                if (r,c) not in walls:
                    reachable.add((r,c))
                    stack.append((r,c))

    while stack:
        r,c = stack.pop()
        for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]:
            nr,nc = r+dr, c+dc
            if 0<=nr<h and 0<=nc<w:
                if (nr,nc) not in walls and (nr,nc) not in reachable:
                    reachable.add((nr,nc))
                    stack.append((nr,nc))

    # Process blobs
    for blob in blobs:
        if len(blob) == 1:
            continue

        blob_set = set(blob)

        # find seed
        seed = None
        for r,c in blob:
            for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]:
                nr,nc = r+dr, c+dc
                if 0<=nr<h and 0<=nc<w:
                    if working[nr,nc] == 0 and (nr,nc) not in reachable:
                        seed = (nr,nc)
                        break
            if seed:
                break

        if seed is None:
            continue

        # collect interior
        interior = set()
        stack = [seed]

        while stack:
            r,c = stack.pop()
            if (r,c) in interior or (r,c) in walls or (r,c) in reachable:
                continue
            interior.add((r,c))
            stack.extend([(r+1,c),(r-1,c),(r,c+1),(r,c-1)])

        if not interior:
            continue

        # dominant color from ORIGINAL grid
        cnt = Counter()
        for r,c in interior:
            v = grid[r,c]
            if v != 0:
                cnt[v] += 1

        if not cnt:
            continue

        fill_color = cnt.most_common(1)[0][0]

        for r,c in interior:
            out[r,c] = fill_color

    return out

def detect_loop_fill_with_boundary(training_sets):
    """
    Upgraded: dynamically scouts obj/outer/inner colors using 8-neighbor halo logic.
    Returns a color_map dict {obj_color: (outer_color, inner_color)} if valid, else False.
    """
    color_map = {}
    found_any = False

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return False

        in_colors = [int(v) for v in np.unique(inp) if v != 0]
        if len(in_colors) != 1:
            return False

        obj_color = in_colors[0]

        # Pass-through example (no closed loops) — valid, skip
        if np.array_equal(inp, out):
            continue

        new_colors = set(int(v) for v in np.unique(out) if v != 0) - {obj_color}
        if len(new_colors) != 2:
            return False

        h, w = inp.shape

        # Find all connected blobs of obj_color
        visited_global = np.zeros((h, w), dtype=bool)
        blobs = []
        for r in range(h):
            for c in range(w):
                if inp[r, c] == obj_color and not visited_global[r, c]:
                    stack, members = [(r, c)], []
                    while stack:
                        y, x = stack.pop()
                        if not (0 <= y < h and 0 <= x < w): continue
                        if visited_global[y, x] or inp[y, x] != obj_color: continue
                        visited_global[y, x] = True
                        members.append((y, x))
                        stack += [(y+1,x),(y-1,x),(y,x+1),(y,x-1)]
                    blobs.append(members)

        outer_votes = {c: 0 for c in new_colors}
        inner_votes = {c: 0 for c in new_colors}

        dirs8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

        for blob in blobs:
            blob_set = set(blob)
            interior = _interior_cells(inp, blob_set)
            if not interior:
                continue

            # Outer halo candidates: non-blob, non-interior cells 8-adjacent to blob
            outer_candidates = set()
            for (r, c) in blob_set:
                for dr, dc in dirs8:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        p = (nr, nc)
                        if p not in blob_set and p not in interior:
                            outer_candidates.add(p)

            # Inner halo candidates: interior cells 8-adjacent to blob
            inner_candidates = set()
            for (r, c) in interior:
                for dr, dc in dirs8:
                    if (r + dr, c + dc) in blob_set:
                        inner_candidates.add((r, c))
                        break

            for (r, c) in outer_candidates:
                v = int(out[r, c])
                if v in outer_votes:
                    outer_votes[v] += 1

            for (r, c) in inner_candidates:
                v = int(out[r, c])
                if v in inner_votes:
                    inner_votes[v] += 1

        if not any(outer_votes.values()) and not any(inner_votes.values()):
            return False

        best_outer = max(outer_votes, key=outer_votes.get)
        best_inner = (new_colors - {best_outer}).pop()
        # Swap if evidence points the other way
        if inner_votes[best_inner] == 0 and outer_votes[best_inner] > outer_votes[best_outer]:
            best_outer, best_inner = best_inner, best_outer

        if obj_color in color_map:
            if color_map[obj_color] != (best_outer, best_inner):
                return False
        else:
            color_map[obj_color] = (best_outer, best_inner)

        found_any = True

    return color_map if found_any else False


def _interior_cells(grid, blob_set):
    """
    Returns the set of cells enclosed by blob_set (unreachable from border via 4-neighbors
    without crossing blob_set).
    Works with both numpy arrays and plain lists-of-lists.
    """
    from collections import deque
    try:
        h, w = grid.shape          # numpy
    except AttributeError:
        h, w = len(grid), len(grid[0])  # list of lists

    visited = set()
    q = deque()

    # Seed from all border cells not in blob
    for r in range(h):
        for c in (0, w - 1):
            p = (r, c)
            if p not in blob_set and p not in visited:
                visited.add(p)
                q.append(p)
    for c in range(w):
        for r in (0, h - 1):
            p = (r, c)
            if p not in blob_set and p not in visited:
                visited.add(p)
                q.append(p)

    while q:
        r, c = q.popleft()
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            p = (nr, nc)
            if 0 <= nr < h and 0 <= nc < w and p not in blob_set and p not in visited:
                visited.add(p)
                q.append(p)

    return {
        (r, c)
        for r in range(h)
        for c in range(w)
        if (r, c) not in blob_set and (r, c) not in visited
    }


def solve_loop_fill_with_boundary(grid, color_map):
    """
    Upgraded: uses 8-neighbor halos for both inner and outer decoration.
    Accepts either a numpy array or list-of-lists for grid.
    color_map: {obj_color: (outer_color, inner_color)}
    """
    import numpy as np
    import copy

    # Normalise to numpy
    if not isinstance(grid, np.ndarray):
        grid = np.array(grid)

    h, w = grid.shape
    out = grid.copy()

    dirs8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    for obj_color, (outer_color, inner_color) in color_map.items():
        visited_global = np.zeros((h, w), dtype=bool)

        for r in range(h):
            for c in range(w):
                if grid[r, c] == obj_color and not visited_global[r, c]:
                    # BFS to find blob
                    stack, members = [(r, c)], []
                    while stack:
                        y, x = stack.pop()
                        if not (0 <= y < h and 0 <= x < w): continue
                        if visited_global[y, x] or grid[y, x] != obj_color: continue
                        visited_global[y, x] = True
                        members.append((y, x))
                        stack += [(y+1,x),(y-1,x),(y,x+1),(y,x-1)]

                    blob_set = set(members)
                    interior = _interior_cells(grid, blob_set)

                    if not interior:
                        continue  # No enclosed region — leave this blob unchanged

                    # --- Inner halo: interior cells 8-adjacent to blob ---
                    for (ir, ic) in interior:
                        for dr, dc in dirs8:
                            if (ir + dr, ic + dc) in blob_set:
                                out[ir, ic] = inner_color
                                break

                    # --- Outer halo: non-blob, non-interior cells 8-adjacent to blob ---
                    for (br, bc) in blob_set:
                        for dr, dc in dirs8:
                            nr, nc = br + dr, bc + dc
                            p = (nr, nc)
                            if (0 <= nr < h and 0 <= nc < w
                                    and p not in blob_set
                                    and p not in interior):
                                out[nr, nc] = outer_color

    return out


def get_components(grid):
    H, W = len(grid), len(grid[0])
    visited = [[False]*W for _ in range(H)]
    components = []

    for r in range(H):
        for c in range(W):
            if grid[r][c] != 0 and not visited[r][c]:
                stack = [(r,c)]
                comp = []
                visited[r][c] = True

                while stack:
                    cr, cc = stack.pop()
                    comp.append((cr, cc))

                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = cr+dr, cc+dc
                        if 0 <= nr < H and 0 <= nc < W:
                            if grid[nr][nc] != 0 and not visited[nr][nc]:
                                visited[nr][nc] = True
                                stack.append((nr,nc))

                components.append(comp)

    return components

def get_inside_components(cropped, border_color):
    H, W = len(cropped), len(cropped[0])
    visited = [[False]*W for _ in range(H)]
    comps = []

    for r in range(H):
        for c in range(W):
            if cropped[r][c] != border_color and cropped[r][c] != 0 and not visited[r][c]:
                stack = [(r,c)]
                comp = []
                visited[r][c] = True

                while stack:
                    cr, cc = stack.pop()
                    comp.append((cr, cc))

                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = cr+dr, cc+dc
                        if 0 <= nr < H and 0 <= nc < W:
                            if not visited[nr][nc] and cropped[nr][nc] == cropped[cr][cc]:
                                visited[nr][nc] = True
                                stack.append((nr,nc))

                comps.append(comp)

    return comps

def detect_e9b4f6fc(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        H, W = len(inp), len(inp[0])

        # get components
        comps = get_components(inp)
        if len(comps) < 2:
            return False

        largest = max(comps, key=len)

        # bounding box of largest
        min_r = min(r for r,_ in largest)
        max_r = max(r for r,_ in largest)
        min_c = min(c for _,c in largest)
        max_c = max(c for _,c in largest)

        h = max_r - min_r + 1
        w = max_c - min_c + 1

        # must roughly match output size
        if not (len(out) == h or len(out) == h-1 or len(out) == h+1):
            return False

        # check border consistency
        cropped = [row[min_c:max_c+1] for row in inp[min_r:max_r+1]]

        edges = []
        for c in range(w):
            edges.append(cropped[0][c])
            edges.append(cropped[h-1][c])
        for r in range(h):
            edges.append(cropped[r][0])
            edges.append(cropped[r][w-1])

        border_color = max(set(edges), key=edges.count)

        # ensure border dominates edges
        if edges.count(border_color) < len(edges) * 0.7:
            return False

        # ensure there are pixels outside
        outside_exists = False
        for r in range(H):
            for c in range(W):
                if inp[r][c] != 0:
                    if not (min_r <= r <= max_r and min_c <= c <= max_c):
                        outside_exists = True

        if not outside_exists:
            return False

    return True

def solve_e9b4f6fc(input_grid):
    H, W = len(input_grid), len(input_grid[0])

    # 1. Find bounding box of large structure
    components = get_components(input_grid)
    largest = max(components, key=len)

    min_r = min(r for r,_ in largest)
    max_r = max(r for r,_ in largest)
    min_c = min(c for _,c in largest)
    max_c = max(c for _,c in largest)

    # crop
    cropped = [row[min_c:max_c+1] for row in input_grid[min_r:max_r+1]]

    # 2. Identify border color (most frequent on edges)
    edge_vals = []
    h, w = len(cropped), len(cropped[0])

    for c in range(w):
        edge_vals.append(cropped[0][c])
        edge_vals.append(cropped[h-1][c])
    for r in range(h):
        edge_vals.append(cropped[r][0])
        edge_vals.append(cropped[r][w-1])

    border_color = max(set(edge_vals), key=edge_vals.count)

    # 3. Collect colors
    inside_colors = set()
    outside_colors = set()

    for r in range(H):
        for c in range(W):
            val = input_grid[r][c]
            if val == 0:
                continue
            if min_r <= r <= max_r and min_c <= c <= max_c:
                if val != border_color:
                    inside_colors.add(val)
            else:
                outside_colors.add(val)

    # 4. Determine replacement colors (robust)
    # get interior components
    inside_comps = get_inside_components(cropped, border_color)

    # sort components by vertical position (centroid row)
    inside_comps.sort(key=lambda comp: sum(r for r,_ in comp)/len(comp))

    # unique colors in that order
    inside_colors_ordered = []
    seen = set()
    for comp in inside_comps:
        r, c = comp[0]
        color = cropped[r][c]
        if color not in seen:
            inside_colors_ordered.append(color)
            seen.add(color)

    # replacement colors (FINAL FIX)
    k = len(inside_colors_ordered)

    # prefer colors outside the square that are NOT already used inside
    valid_outside = sorted(
        c for c in outside_colors
        if c not in inside_colors and c != border_color
    )

    # fallback if not enough colors
    if len(valid_outside) < k:
        valid_outside = sorted(
            c for c in outside_colors
            if c != border_color
        )

    replacement_colors = valid_outside[:k]

    # final safety fallback
    if len(replacement_colors) < k:
        replacement_colors = replacement_colors + valid_outside
        replacement_colors = replacement_colors[:k]

    # build mapping
    mapping = {}
    for i, col in enumerate(inside_colors_ordered):
        mapping[col] = replacement_colors[i]


    # 5. Apply mapping
    result = []
    for r in range(h):
        new_row = []
        for c in range(w):
            val = cropped[r][c]
            if val == border_color:
                new_row.append(val)
            elif val in mapping:
                new_row.append(mapping[val])
            else:
                new_row.append(val)
        result.append(new_row)

    return result

def detect_tetris_drop_problem(training_sets):
    """
    Detect ARC task 67c52801:
    Objects are dropped into shelf gaps, possibly rotated,
    such that each object exactly fits one slot.
    """

    if not training_sets:
        return False

    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            return False

        pred = solve_tetris_drop_problem(inp)

        if pred is None:
            return False

        if not np.array_equal(pred, out):
            return False

    return True


def solve_tetris_drop_problem(grid):
    """
    Solve ARC task 67c52801.

    Floating objects are packed into zero-gaps in the shelf row.
    Objects may rotate 90 degrees to fit.
    """

    from itertools import permutations
    import numpy as np

    h, w = grid.shape

    if h < 2:
        return None

    floor_row = h - 1
    shelf_row = h - 2

    # ------------------------------------------------------------------
    # Validate floor
    # ------------------------------------------------------------------

    floor_color = int(grid[floor_row, 0])

    if floor_color == 0:
        return None

    if not np.all(grid[floor_row] == floor_color):
        return None

    # ------------------------------------------------------------------
    # Find shelf gaps
    # ------------------------------------------------------------------

    shelf = grid[shelf_row]

    slots = []

    c = 0

    while c < w:

        if shelf[c] == 0:

            start = c

            while c < w and shelf[c] == 0:
                c += 1

            slots.append((start, c - 1))

        else:
            c += 1

    if not slots:
        return None

    slot_widths = [b - a + 1 for a, b in slots]

    # ------------------------------------------------------------------
    # Extract floating objects
    # ------------------------------------------------------------------

    upper = grid[:shelf_row].copy()

    # Ignore floor-colored shelf supports
    upper[upper == floor_color] = 0

    object_colors = [int(x) for x in np.unique(upper) if x != 0]

    objects = []

    for color in object_colors:

        rows, cols = np.where(upper == color)

        rmin, rmax = rows.min(), rows.max()
        cmin, cmax = cols.min(), cols.max()

        sub = upper[rmin:rmax+1, cmin:cmax+1].copy()

        objects.append((color, sub))

    # Must match number of slots
    if len(objects) != len(slots):
        return None

    # ------------------------------------------------------------------
    # Search for valid assignment
    # ------------------------------------------------------------------

    assignment = None

    for perm in permutations(range(len(objects))):

        rotations = []

        valid = True

        for slot_i, obj_i in enumerate(perm):

            slot_w = slot_widths[slot_i]

            _, obj = objects[obj_i]

            oh, ow = obj.shape

            # Fits without rotation
            if ow == slot_w:
                rotations.append(False)

            # Fits rotated
            elif oh == slot_w:
                rotations.append(True)

            else:
                valid = False
                break

        if valid:
            assignment = (perm, rotations)
            break

    if assignment is None:
        return None

    # ------------------------------------------------------------------
    # Build output
    # ------------------------------------------------------------------

    out = np.zeros_like(grid)

    # Preserve floor
    out[floor_row] = grid[floor_row]

    # Preserve shelf supports
    for c in range(w):
        if shelf[c] == floor_color:
            out[shelf_row, c] = floor_color

    perm, rotations = assignment

    for slot_i, obj_i in enumerate(perm):

        slot_start, _ = slots[slot_i]

        color, obj = objects[obj_i]

        placed = np.rot90(obj, 1) if rotations[slot_i] else obj

        ph, pw = placed.shape

        # Bottom-align object onto shelf
        top_row = shelf_row - ph + 1

        for r in range(ph):
            for c in range(pw):

                if placed[r, c] != 0:

                    out[top_row + r, slot_start + c] = color

    return out

def detect_connect_markers_path(training_sets):
    for arcset in training_sets:
        inp = arcset.get_input_data().data()
        out = arcset.get_output_data().data()

        if inp.shape != out.shape:
            print("print 3")
            return False

        in_colors = list(set(inp.flatten()) - {0})
        if len(in_colors) != 2:
            print("print 2")
            return False

        # exactly two single dots in input
        dots = []
        for c in in_colors:
            ys, xs = np.where(inp == c)
            if len(ys) != 1:
                print("print 1")
                return False
            dots.append((c, int(ys[0]), int(xs[0])))

        out_colors = list(set(out.flatten()) - {0})
        if len(out_colors) != 3:
            print("length fail")
            return False

        line_candidates = [c for c in out_colors if c not in in_colors]
        if len(line_candidates) != 1:
            print("candidate fail")
            return False
        line_color = line_candidates[0]

        # try both start/end assignments to validate
        valid = False
        for i in range(2):
            start_color, sy, sx = dots[i]
            end_color, ey, ex   = dots[1 - i]

            pred = solve_connect_markers_path(inp, sy, sx, ey, ex, start_color, end_color, line_color)
            if pred is not None and np.array_equal(pred, out):
                valid = True
                break

        if not valid:
            print("valid fail")
            return False

    return True


def solve_connect_markers_path(grid, sy, sx, ey, ex, start_color, end_color, line_color):
    out = grid.copy()

    cy, cx = sy, sx

    row_diff = ey - sy
    col_diff = ex - sx

    dy = 1 if row_diff > 0 else -1
    dx = 1 if col_diff > 0 else -1

    diag_steps = min(abs(row_diff), abs(col_diff)) - 1
    if diag_steps < 0:
        diag_steps = 0

    for _ in range(diag_steps):
        cy += dy
        cx += dx
        out[cy, cx] = line_color

    while abs(cy - ey) > 1:
        cy += dy
        out[cy, cx] = line_color

    while abs(cx - ex) > 1:
        cx += dx
        out[cy, cx] = line_color

    out[sy, sx] = start_color
    out[ey, ex] = end_color

    return out

class ArcAgent:
    def __init__(self):
        """
        You may add additional variables to this init method. Be aware that it gets called only once
        and then the make_predictions method will get called several times.
        """
        pass

    def make_predictions(self, arc_problem: ArcProblem) -> list[np.ndarray]:
        """
        Write the code in this method to solve the incoming ArcProblem.
        Your agent will receive 1 problem at a time.

        You can add up to THREE (3) the predictions to the
        predictions list provided below that you need to
        return at the end of this method.

        In the Autograder, the test data output in the arc problem will be set to None
        so your agent cannot peek at the answer (even on the public problems).

        Also, if you return more than 3 predictions in the list it
        is considered an ERROR and the test will be automatically
        marked as INCORRECT.
        """
        '''
        The next 2 lines are only an example of how to populate the predictions list.
        This will just be an empty answer the size of the input data;
        delete it before you start adding your own predictions.
        '''
        # output = np.zeros_like(arc_problem.test_set().get_input_data().data())
        # predictions.append(output)
        training_sets = arc_problem.training_set()
        test_input = arc_problem.test_set().get_input_data().data()

        predictions = []

        test_input = arc_problem.test_set().get_input_data().data()
        grid = test_input.copy()

        train_pairs = [
            (arcset.get_input_data().data(), arcset.get_output_data().data())
            for arcset in training_sets
        ]
        # temporary diagonistics for debugging
        toward_anchor = detect_move_toward_anchor(training_sets)
        print(f"DEBUG toward_anchor: {toward_anchor}")
        shift_result = detect_pure_shift(training_sets)
        print(f"DEBUG shift_result: {shift_result}")
        # Fast path: move toward anchor
        toward_anchor = detect_move_toward_anchor(training_sets)
        print(f"DEBUG about to check toward_anchor: {toward_anchor}")
        if toward_anchor is not None:
            print("DEBUG entered toward_anchor block")
            mover_color, anchor_color = toward_anchor
            mover_pts = np.argwhere(test_input == mover_color)
            anchor_pts_test = np.argwhere(test_input == anchor_color)
            #print(f"DEBUG2 mover_pts shape: {mover_pts.shape}, anchor shape: {anchor_pts_test.shape}")
            if len(mover_pts) >= 1 and len(anchor_pts_test) >= 1:
                mr, mc = int(mover_pts[0][0]), int(mover_pts[0][1])
                ar, ac = int(anchor_pts_test[0][0]), int(anchor_pts_test[0][1])
                step_r = (1 if ar - mr > 0 else -1 if ar - mr < 0 else 0)
                step_c = (1 if ac - mc > 0 else -1 if ac - mc < 0 else 0)
                result = test_input.copy()
                result[mr, mc] = 0
                nr, nc = mr + step_r, mc + step_c
                #print(f"DEBUG3 moving {mover_color} from ({mr},{mc}) to ({nr},{nc})")
                if 0 <= nr < result.shape[0] and 0 <= nc < result.shape[1]:
                    result[nr, nc] = mover_color
                return [result]
        #following fast paths account for milestone D
        # Fast path: connect markers (992798f6.json version)
        if detect_connect_markers_path(training_sets):
            inp = training_sets[0].get_input_data().data()
            in_colors = list(set(inp.flatten()) - {0})
            dots_train = []
            for c in in_colors:
                ys, xs = np.where(inp == c)
                dots_train.append((c, int(ys[0]), int(xs[0])))

            out_colors = list(set(training_sets[0].get_output_data().data().flatten()) - {0})
            line_color = [c for c in out_colors if c not in in_colors][0]

            # find correct start/end assignment using training data
            pred = None
            for i in range(2):
                start_color, sy_tr, sx_tr = dots_train[i]
                end_color,   ey_tr, ex_tr = dots_train[1 - i]

                train_pred = solve_connect_markers_path(
                    inp, sy_tr, sx_tr, ey_tr, ex_tr,
                    start_color, end_color, line_color
                )
                if np.array_equal(train_pred, training_sets[0].get_output_data().data()):
                    # now extract the SAME colored dots from test_input
                    ys1, xs1 = np.where(test_input == start_color)
                    ys2, xs2 = np.where(test_input == end_color)
                    sy_te, sx_te = int(ys1[0]), int(xs1[0])
                    ey_te, ex_te = int(ys2[0]), int(xs2[0])

                    pred = solve_connect_markers_path(
                        test_input, sy_te, sx_te, ey_te, ex_te,
                        start_color, end_color, line_color
                    )
                    break

            if pred is not None:
                return [pred]
        #Fast path: if both colors are same/combined make the pixel blank 
        # if blank, combined, make pixel color pink
        xor_result = solve_xor_two_halves(training_sets, test_input)
        if xor_result is not None:
            return [xor_result]
        #Fast path: if pixel on both on sides is blue or pixel on either side is blue, output blue
        #if pixel is black on both sides, output black
        or_result = solve_or_two_panels(training_sets, test_input)
        if or_result is not None:
            return [or_result]
        #Fast path: pasting all colored pixels that aren't black inside of a 3x3 grid
        count_result = solve_count_inside_rectangle(training_sets, test_input)
        if count_result is not None:
            return [count_result]
        #Fast path: if both sides fit together like puzzle pieces, then fit it together
        # if not, return only the left side 
        overlay_test_result = solve_panel_overlay_test(training_sets, test_input)
        if overlay_test_result is not None:
            return [overlay_test_result]
        #Fast path: learns exactly which rotation/reflection goes in each tile position from training, 
        # then applies the same pattern to test
        tile_result = solve_tile_3x3(training_sets, test_input)
        if tile_result is not None:
            return [tile_result]
        #Fast path: use value based mapping to create line between 2 marked points
        line_path_map_result = solve_path_value_mapping(training_sets, test_input)
        if line_path_map_result is not None:
            return [line_path_map_result]
        #Fast path: create lines between pluses in a grid
        result = solve_plus_arm_connections(training_sets, test_input)
        if result is not None:
            return [result]
        #Fast path:  Draw a diamond from the center, 
        #then keep only interior points that satisfy a parity and directional modular constraint.
        result = solve_diamond_parity(training_sets, test_input)
        if result is not None:
            return [result]
        

        #Fast path: hollow out filled rectangles, keeping only the border
        hollow_result = solve_hollow_rectangle(training_sets, test_input)
        if hollow_result is not None:
            return [hollow_result]
        # Fast path: interior pixels have gravity for their respective colors
        gravity_result = solve_gravity_to_wall(training_sets, test_input)
        if gravity_result is not None:
            return [gravity_result]
        # Fast path: solves 3de23699 problem
        if detect_anchor_interior_extraction(training_sets):
            pred = solve_anchor_interior_extraction(training_sets, test_input)
            if pred is not None:
                return [pred]
        #Fast path: solves 5c0a986e problem 
        if detect_two_object_diagonal_tails(training_sets):
            pred = solve_two_object_diagonal_tails(training_sets, test_input)
            if pred is not None:
                return [pred]

        #Fast path solves f35d900a problem    
        if detect_frame_blocks(training_sets):
            pred = solve_frame_blocks(training_sets, test_input)
            if pred is not None:
                return [pred]

        # Fast path: frequency staircase (9af7a82c pattern)
        if detect_frequency_staircase(training_sets):
            vals, cnts = np.unique(test_input, return_counts=True)
            color_freqs = sorted(
                [(int(v), int(c)) for v, c in zip(vals, cnts) if v != 0],
                key=lambda x: -x[1]
            )
            if color_freqs:
                n_colors = len(color_freqs)
                max_freq = color_freqs[0][1]
                result = np.zeros((max_freq, n_colors), dtype=test_input.dtype)
                for r in range(max_freq):
                    col_idx = 0
                    for color, freq in color_freqs:
                        if freq > r:
                            result[r, col_idx] = color
                        col_idx += 1
                return [result]
        # Fast path: Closed loop recolor (Milestone C) (b2862040.json?)
        color_map = detect_closed_loop_recolor(training_sets)

        if color_map is not None:
            pred = solve_closed_loops(training_sets, test_input)
            return [pred]
        # Fast path: two divider 3-panel merge
        if detect_two_dividers_three_segments(training_sets):
            pred = solve_two_dividers_three_segments(training_sets, test_input)
            if pred is not None:
                return [pred]
        # Fast path: solves 18419cfa problem    
        if detect_cyan_contains_red_mirror(training_sets):
            pred = solve_cyan_red_mirror(test_input)
            return [pred]
        #Fast path: create staircase where each color occupies a number of blocks 
        # equal to how many times it appeared in test_input
        if detect_square_grid_staircase(training_sets):
            pred = solve_square_grid_staircase(test_input)
            if pred is not None:
                return [pred]
        #Fast path: symmetry detection problem for patterns split by grid
        if detect_tile_propagation(training_sets):
            pred = solve_tile_propagation_task(test_input)
            if pred is not None:
                return pred
        
        #Fast path: detect and fill loops that with the color w/ highest amount of
        # pixels inside of the closed loops
        if detect_4b6b68e5(training_sets):
            pred = solve_4b6b68e5(test_input)
            if pred is not None:
                return [pred]
        #Fast path: solve d931c21c.json  
        # if detect_loop_fill_with_boundary(training_sets):
        #     pred = solve_loop_fill_with_boundary(test_input)
        #     if pred is not None:
        #         return [pred]
        # Fast path: solve d931c21c.json
        halo_map = detect_loop_fill_with_boundary(training_sets)
        if halo_map:
            in_colors = [int(v) for v in np.unique(test_input) if v != 0]
            if len(in_colors) == 1 and in_colors[0] in halo_map:
                pred = solve_loop_fill_with_boundary(test_input, halo_map)
                if pred is not None:
                    return [pred]
        # Fast path: solves e9b4f6fc training problem
        if detect_e9b4f6fc(training_sets):
            return [solve_e9b4f6fc(test_input)]
        # Fast path: tetris drop packing
        if detect_tetris_drop_problem(training_sets):
            pred = solve_tetris_drop_problem(test_input)
            if pred is not None:
                return [pred]
        
        if is_row_fill_problem(training_sets):
            predictions.append(FillRowIfSameEndsOp().apply(test_input))
        # Base transforms (always included)
        transforms = [
            Transformation("identity", lambda g: g.copy()),
            Transformation("rot90", TransformationLibrary.rotate_90),
            Transformation("rot180", TransformationLibrary.rotate_180),
            Transformation("rot270", TransformationLibrary.rotate_270),
            Transformation("flip_h", TransformationLibrary.horizontal_flip),
            Transformation("flip_v", TransformationLibrary.vertical_flip),
            Transformation("transpose", TransformationLibrary.transpose),
            Transformation("crop", TransformationLibrary.crop_nonzero),
            Transformation("align_top_left", TransformationLibrary.align_top_left),
            Transformation("intersect_sides", TransformationLibrary.intersect_sides_at_divider),
        ]

        transforms.append(
            Transformation("largest_obj", TransformationLibrary.extract_largest_object)
        )
        transforms.append(
            Transformation("smallest_obj", TransformationLibrary.extract_smallest_object)
        )

        transforms.append(
            Transformation("remove_bg", TransformationLibrary.remove_most_common_color)
        )
        transforms.extend([
            Transformation("mirror_ud", TransformationLibrary.mirror_ud),
            Transformation("mirror_du", TransformationLibrary.mirror_du),
            Transformation("mirror_lr", TransformationLibrary.mirror_lr),
            Transformation("mirror_rl", TransformationLibrary.mirror_rl),
        ])
        transforms.append(
            Transformation(
                "compare_halves_intersection",
                TransformationLibrary.compare_halves_intersection
            )
        )

        transforms.append(
            Transformation(
                "compare_halves_zero_intersection",
                TransformationLibrary.compare_halves_zero_intersection
            )
        )
        transforms.append(
            Transformation(
                "compare_halves_union",
                TransformationLibrary.compare_halves_union
            )
        )
        #stuff we trying to fix xor mask permuted?
        transforms.append(
            Transformation(
                "vertical_xor_learned",
                TransformationLibrary.compare_vertical_halves_xor_learned,
                {"train_pairs": train_pairs}
            )
        )
        transforms.append(
            Transformation(
                "draw_spiral",
                TransformationLibrary.draw_spiral,
                {"train_pairs": train_pairs}
            )
        )
        transforms.append(
            Transformation(
                "diagonal_rays_from_point",
                TransformationLibrary.diagonal_rays_from_point
            )
        )
        # technically a fast path?
        params = detect_macro_block_expansion(training_sets)
        if params:
            pred = TransformationLibrary.expand_points_to_macro_blocks(
                test_input,
                block_size=params["block_size"],
                fill_color=params["fill_color"]
            )
            if pred is not None:
                return [pred]

        # if detect_minority_mask_recolor(training_sets):
        #     pred = TransformationLibrary.minority_mask_recolor(test_input)
        #     if pred is not None:
        #         return [pred]
            
        mask_color = infer_mask_color(training_sets)

        if mask_color is not None:
            pred = TransformationLibrary.learned_mask_recolor(
                test_input,
                mask_color
            )
            if pred is not None:
                return [pred]
        transforms.append(
            Transformation(
                "recolor_border",
                TransformationLibrary.recolor_border
            )
        )
        transforms.append(
            Transformation(
                "fill_bounding_box",
                TransformationLibrary.fill_bounding_box
            )
        )
        transforms.append(
            Transformation(
                "swap_inner_outer",
                TransformationLibrary.swap_inner_outer
            )
        )
        transforms.append(
            Transformation(
                "recolor_interior",
                TransformationLibrary.recolor_object_interior
            )
        )
        transforms.append(Transformation("stack_objects", TransformationLibrary.stack_objects_vertically))
         
        # ===== NEW OPS (ADD RIGHT HERE) =====

        transforms.append(
            Transformation(
                "fill_row_same_ends",
                lambda g: FillRowIfSameEndsOp().apply(g)
            )
        )

        transforms.append(
            Transformation(
                "draw_line_horizontal",
                lambda g: DrawLineFromPixelOp("horizontal").apply(g)
            )
        )

        transforms.append(
            Transformation(
                "draw_line_vertical",
                lambda g: DrawLineFromPixelOp("vertical").apply(g)
            )
        )

        for direction in ["up", "down", "left", "right"]:
            transforms.append(
                Transformation(
                    f"draw_half_line_{direction}",
                    lambda g, d=direction: DrawHalfLineFromPixelOp(d).apply(g)
                )
            )

        transforms.append(
            Transformation(
                "compare_halves_custom",
                lambda g: CompareHalvesCustomOp().apply(g)
            )
        )

        transforms.append(
            Transformation(
                "row_fill_between",
                lambda g: RowWiseOp(fill_between).apply(g)
            )
        )

        transforms.append(
            Transformation(
                "recolor_largest_loop",
                lambda g: RecolorLargestLoopOp().apply(g)
            )
        )

        transforms.append(
            Transformation(
                "recolor_all_loops",
                lambda g: RecolorAllLoopsOp().apply(g)
            )
        )

        transforms.append(
            Transformation(
                "recolor_closed_loops_by_color",
                lambda g: RecolorClosedLoopsByColorOp().apply(g)
            )
        )

        transforms.append(
            Transformation(
                "reflect_interior_outside",
                lambda g: ReflectInteriorOutsideOp().apply(g)
            )
        )

        transforms.append(
            Transformation("fill_holes", TransformationLibrary.fill_holes)
        )

        transforms.append(
            Transformation(
                "diagonal_expand",
                lambda g: DiagonalExpandOp().apply(g)
            )
        )
        
        transforms.append(
            Transformation(
                "diagonal_tail",
                lambda g: DiagonalTailOp().apply(g)
            )
        )

        # transforms.append(
        #     Transformation(
        #         "diagonal_connect",
        #         lambda g: DiagonalConnectOp().apply(g)
        #     )
        # )
        
        transforms.append(
            Transformation(
                "merge_halves_at_divider",
                TransformationLibrary.merge_halves_at_divider
            )
        )

        for bg_fill, interior_fill in [(3, 2), (2, 3), (1, 2), (3, 0)]:
            transforms.append(
                Transformation(
                    f"fill_bg_{bg_fill}_interior_{interior_fill}",
                    lambda g, b=bg_fill, i=interior_fill: FillBackgroundAndInteriorOp(b, i).apply(g)
                )
            )

        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr != 0 or dc != 0:
                    transforms.append(
                        Transformation(
                            f"shift_{dr}_{dc}",
                            TransformationLibrary.shift,
                            {"dr": dr, "dc": dc}
                        )
                    )
        # Fast path: pure rotation
        rotation_k = detect_pure_rotation(training_sets)
        if rotation_k is not None:
            return [np.rot90(test_input, rotation_k)]

        # Fast path: pure shift
        shift_result = detect_pure_shift(training_sets)
        if shift_result is not None:
            dr, dc = shift_result
            return [TransformationLibrary.shift(test_input, dr, dc)]

        # Fast path: staircase fill (bbc9ae5d)
        if detect_staircase_pattern(training_sets):
            src_row = test_input[0]
            cols = len(src_row)
            nonzero_vals = src_row[src_row != 0]
            if len(nonzero_vals) > 0:
                color = int(nonzero_vals[0])
                start_w = int(np.sum(src_row != 0))
                rows = cols // 2
                result = np.zeros((rows, cols), dtype=test_input.dtype)
                for r in range(rows):
                    w = min(start_w + r, cols)
                    result[r, :w] = color
                return [result]
        # Fast path: column staircase
        if detect_column_staircase(training_sets):
            best_arcset = max(training_sets, key=lambda a: a.get_output_data().data().shape[0])
            ref_out = best_arcset.get_output_data().data()
            out_rows, out_cols = ref_out.shape
            # Get the source row (test input row 0 or only row)
            src_row = test_input[0] if test_input.shape[0] == 1 else test_input[0]
            # Get nonzero columns from source in order
            src_nonzero = [(c, int(src_row[c])) for c in range(len(src_row)) if src_row[c] != 0]
            result = np.zeros((out_rows, out_cols), dtype=test_input.dtype)
            for r in range(out_rows):
                keep_count = int(np.sum(ref_out[r] != 0))
                for i, (c, val) in enumerate(src_nonzero[:keep_count]):
                    if c < out_cols:
                        result[r, c] = val
            return [result]

        # Fast path: minority pixel draws line upward
        # Try it on training and verify before committing
        # minority_line_works = True
        # for arcset in training_sets:
        #     inp_t = arcset.get_input_data().data()
        #     out_t = arcset.get_output_data().data()
        #     if inp_t.shape != out_t.shape:
        #         minority_line_works = False
        #         break
        #     found_t = find_minority_color_pixel(inp_t)
        #     if not found_t:
        #         minority_line_works = False
        #         break
        #     color_t, (r_t, c_t) = found_t
        #     pred_t = inp_t.copy()
        #     pred_t[:r_t, c_t] = color_t
        #     if not np.array_equal(pred_t, out_t):
        #         minority_line_works = False
        #         break
        # if minority_line_works:
        #     result = test_input.copy()
        #     found = find_minority_color_pixel(test_input)
        #     if found:
        #         color, (r, c) = found
        #         result[:r, c] = color
        #         return [result]
        # Fast path: minority pixel draws line in open direction
        if detect_minority_pixel_line(training_sets):
            result_info = find_minority_line_direction(test_input)
            if result_info:
                color, r, c, direction = result_info
                result = test_input.copy()
                rows, cols = test_input.shape
                dr = {'up': -1, 'down': 1, 'left': 0, 'right': 0}[direction]
                dc = {'up': 0, 'down': 0, 'left': -1, 'right': 1}[direction]
                rr, cc = r + dr, c + dc
                while 0 <= rr < rows and 0 <= cc < cols:
                    if test_input[rr, cc] == 0:
                        result[rr, cc] = color
                    rr += dr
                    cc += dc
                return [result]

        # Fast path: 4-fold tiling
        if detect_fourfold_tiling(training_sets):
            inp = test_input
            result = np.block([
                [inp, np.fliplr(inp)],
                [np.flipud(inp), np.rot90(inp, 2)]
            ])
            return [result]

        # Color mapping detection
        mapping = detect_color_mapping(training_sets)
        learned_mapping = learn_pairwise_mapping(training_sets)

        if learned_mapping:
            transforms.append(
                Transformation(
                    "learned_mapping",
                    lambda g: apply_learned_mapping(g, learned_mapping)
                )
            )
        if mapping:
            transforms.append(
                Transformation(
                    "color_map",
                    TransformationLibrary.color_map,
                    {"mapping": mapping}
                )
            )

        # Uniform output detection
        single_color = detect_single_color_replacement(training_sets)
        if single_color is not None:
            transforms.append(
                Transformation(
                    "fill_color",
                    TransformationLibrary.fill_color,
                    {"color": single_color}
                )
            )


        colors = set()
        for arcset in training_sets:
            colors.update(np.unique(arcset.get_input_data().data()))

        for color in colors:
            transforms.append(
                Transformation(
                    f"keep_color_{color}",
                    TransformationLibrary.keep_color,
                    {"color": color}
                )
            )
        # Try single transformations first
        candidate_predictions = []
        scored_transforms = []

        for t in transforms:
            total_score = 0
            valid = True

            for arcset in training_sets:
                inp = arcset.get_input_data().data()
                out = arcset.get_output_data().data()

                pred = t.apply_transform(inp)
                if pred is None:
                    valid = False
                    break

                score = safe_match_score(pred, out)
                if score < 0:
                    valid = False
                    break

                total_score += score

            if valid:
                scored_transforms.append((total_score, t))

        # Also try crop then transform
        for t in list(transforms):
            total_score = 0
            valid = True
            for arcset in training_sets:
                inp = arcset.get_input_data().data()
                out = arcset.get_output_data().data()
                cropped = TransformationLibrary.crop_nonzero(inp)
                pred = t.apply_transform(cropped)
                if pred is None:
                    valid = False
                    break
                score = safe_match_score(pred, out)
                if score < 0:
                    valid = False
                    break
                total_score += score
            if valid:
                # wrap as a composed transform
                crop_t = t  # capture
                scored_transforms.append((total_score, Transformation(
                    f"crop_then_{t.name}",
                    lambda g, _t=crop_t: _t.apply_transform(TransformationLibrary.crop_nonzero(g))
                )))
        # NOW sort AFTER loop
        scored_transforms.sort(reverse=True, key=lambda x: x[0])

        # NOW generate predictions
        for score, t in scored_transforms[:3]:
            result = t.apply_transform(test_input)
            if result is not None:
                candidate_predictions.append(result)
        if candidate_predictions and scored_transforms and scored_transforms[0][0] >= len(training_sets):
            return candidate_predictions[:3]  

        # Try "largest object directly" shortcut
        for arcset in training_sets:
            inp = arcset.get_input_data().data()
            out = arcset.get_output_data().data()

            largest = TransformationLibrary.extract_largest_object(inp)
            largest = TransformationLibrary.crop_nonzero(largest)

            if np.array_equal(largest, out):
                test_largest = TransformationLibrary.extract_largest_object(test_input)
                return [TransformationLibrary.crop_nonzero(test_largest)]

        pattern_type = detect_pattern_type(training_sets)
        # ===== NEW DSL SEARCH (THIS IS THE FIX) =====
        # ===== OBJECT-CENTRIC SEARCH =====
        programs = generate_object_programs(training_sets)

        scored_programs = []

        for program in programs:
            total_score = 0
            valid = True

            for arcset in training_sets:
                grid = arcset.get_input_data().data().copy()
                out = arcset.get_output_data().data()

                for op in program:
                    grid = op.apply(grid)
                    if grid is None:
                        valid = False
                        break

                if not valid:
                    break

                if grid is None or grid.shape != out.shape:
                    valid = False
                    break

                score = safe_match_score(grid, out)
                total_score += score

            if valid:
                scored_programs.append((total_score, program))

        # sort best
        scored_programs.sort(reverse=True, key=lambda x: x[0])

        # ===== PREDICTIONS =====
        predictions.extend(candidate_predictions[:3])

        for score, program in scored_programs[:3]:
            grid = test_input.copy()

            for op in program:
                grid = op.apply(grid)
                if grid is None:
                    break

            if grid is not None:
                predictions.append(grid)

        # fallback ONLY if empty
        if not predictions:
            for score, program in scored_programs[:3]:
                grid = test_input.copy()

                for op in program:
                    grid = op.apply(grid)
                    if grid is None:
                        break

                if grid is not None:
                    predictions.append(grid)

        # ABSOLUTE LAST RESORT: always return something
        if not predictions:
            predictions.append(test_input.copy())
            predictions.append(TransformationLibrary.horizontal_flip(test_input))
            predictions.append(TransformationLibrary.vertical_flip(test_input))

        return predictions[:3]