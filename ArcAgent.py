import numpy as np

from ArcProblem import ArcProblem
from ArcData import ArcData
from ArcSet import ArcSet
from typing import Callable, Any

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


class ComposeOp(Operation):
    def __init__(self, ops):
        self.ops = ops

    def apply(self, grid):
        for op in self.ops:
            grid = op.apply(grid)
            if grid is None:
                return None
        return grid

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


class StackObjectsOp(Operation):
    def apply(self, grid):
        return TransformationLibrary.stack_objects_vertically(grid)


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

def generate_dsl_programs(training_sets):
    programs = []

    k = detect_pure_rotation(training_sets)
    mapping = detect_color_mapping(training_sets)
    fill_color = detect_single_color_replacement(training_sets)

    # ===== SIMPLE GLOBAL PROGRAMS =====
    if k is not None:
        programs.append(ComposeOp([RotateOp(k)]))

    if mapping:
        programs.append(ComposeOp([ColorMapOp(mapping)]))

    if fill_color is not None:
        programs.append(ComposeOp([FillOp(fill_color)]))

    programs.append(ComposeOp([CropOp()]))
    programs.append(ComposeOp([LargestObjectOp()]))

    # ===== OBJECT-LEVEL PROGRAMS (NEW CORE POWER) =====

    # Apply rotation per object
    for rot in [1, 2, 3]:
        programs.append(
            ComposeOp([
                MapObjectsOp(RotateOp(rot))
            ])
        )

    # Apply color mapping per object
    if mapping:
        programs.append(
            ComposeOp([
                MapObjectsOp(ColorMapOp(mapping))
            ])
        )

    # Extract largest object THEN transform
    programs.append(
        ComposeOp([
            SelectLargestObjectOp(),
            CropOp()
        ])
    )

    # Stack objects vertically
    programs.append(
        ComposeOp([
            StackObjectsOp()
        ])
    )

    # Strong combo patterns (VERY important)
    if mapping:
        programs.append(
            ComposeOp([
                SelectLargestObjectOp(),
                CropOp(),
                ColorMapOp(mapping)
            ])
        )

    programs.append(
        ComposeOp([
            SelectLargestObjectOp(),
            CropOp()
        ])
    )

    return programs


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

class DifferenceAnalyzer:
    def analyze_shape(input_grid, output_grid):
        return {
            "input_shape": input_grid.shape,
            "output_shape": output_grid.shape,
            "shape_changed": input_grid.shape != output_grid.shape
        }

def safe_match_score(pred, out):
    if pred is None:
        return -1.0

    if pred.shape != out.shape:
        return -1.0  # strong penalty for wrong shape

    return np.sum(pred == out) / out.size

class BeamSearchEngine:
    def __init__(self, transforms):
        self.transforms = transforms

    def search(self, training_sets, max_depth=4, beam_width=30):
        beam = [[]]

        for depth in range(max_depth):
            candidates = []

            for program in beam:
                for transform in self.transforms:
                    new_program = program + [transform]
                    candidates.append(new_program)

            if not candidates:
                break

            scored = [
                (self.score(p, training_sets), p)
                for p in candidates
            ]

            # First check if any candidate perfectly solves training
            for _, program in scored:
                if Verifier.verifies(program, training_sets):
                    return [program]

            # Otherwise prune to beam width
            scored.sort(reverse=True, key=lambda x: x[0])
            beam = [p for _, p in scored[:beam_width]]

        return []
    
    def score(self, program, training_sets):
        scores = []

        for arcset in training_sets:
            inp = arcset.get_input_data().data()
            out = arcset.get_output_data().data()

            pred = apply_program(program, inp)

            if pred is None:
                return -1000

            # Shape penalty
            if pred.shape != out.shape:
                scores.append(-100)
                continue

            score = 0

            # Shape match bonus
            score += 50

            # Pixel accuracy
            correct = safe_match_score(pred, out)
            total = out.size
            score += correct * 100
            # Object count reward
            if len(find_objects(pred)) == len(find_objects(out)):
                score += 30

            # Bounding box size reward
            pred_crop = TransformationLibrary.crop_nonzero(pred)
            out_crop = TransformationLibrary.crop_nonzero(out)

            if pred_crop.shape == out_crop.shape:
                score += 20
            # Color distribution similarity
            pred_colors, pred_counts = np.unique(pred, return_counts=True)
            out_colors, out_counts = np.unique(out, return_counts=True)

            if len(pred_colors) == len(out_colors):
                score += 10

            if set(np.unique(pred)) == set(np.unique(out)):
                score += 20

            # Reward matching dominant color
            if pred_counts.argmax() == out_counts.argmax():
                score += 10
            # Strong penalty if too empty
            if np.count_nonzero(pred) < np.count_nonzero(out) * 0.5:
                score -= 50

            # Strong penalty if too filled
            if np.count_nonzero(pred) > np.count_nonzero(out) * 2:
                score -= 50

            names = [t.name for t in program]

            # Reward common useful combos
            if "crop" in names and "largest_obj" in names:
                score += 20

            if "remove_bg" in names and "crop" in names:
                score += 20

            if "keep_color" in " ".join(names):
                score += 10
            
            if pred.shape == out.shape:
                overlap = np.logical_and(pred != 0, out != 0)
                score += np.sum(overlap) / out.size * 50

            scores.append(score)

        # Key change: use MIN score instead of sum
        return min(scores)
class Verifier:
    @staticmethod
    def verifies(program, training_sets):
        for arcset in training_sets:
            inp = arcset.get_input_data().data()
            out = arcset.get_output_data().data()

            pred = apply_program(program, inp)

            if pred is None:
                return False

            if not np.array_equal(pred, out):
                return False

        return True
    
def apply_program(program, grid):
        for t in program:
            grid = t.apply_transform(grid)
            if grid is None:
                return None
        return grid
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
def select_relevant_transforms(training_sets, transforms):
    selected = []

    for t in transforms:
        useful = False

        for arcset in training_sets:
            inp = arcset.get_input_data().data()
            out = arcset.get_output_data().data()

            pred = t.apply_transform(inp)
            if pred is None:
                continue

            # If transform improves similarity, keep it
            if pred.shape == out.shape:
                match_after = safe_match_score(pred, out)
            else:
                # reward getting closer in size
                match_after = -abs(pred.size - out.size)

            if inp.shape == out.shape:
                match_before = safe_match_score(inp, out)
            else:
                match_before = -abs(inp.size - out.size)

            if match_after > match_before:
                useful = True
                break
        if useful:
            selected.append(t)

    # fallback if nothing selected
    return selected if selected else transforms[:10]
def run_dsl_program(program, grid):
    try:
        return program.apply(grid)
    except:
        return None

def generate_dsl_programs(primitives, max_depth=3):
    programs = [[]]

    for _ in range(max_depth):
        new_programs = []
        for p in programs:
            for prim in primitives:
                new_programs.append(p + [prim])
        programs += new_programs

    return programs
def build_dsl_primitives(transforms):
    primitives = []

    for t in transforms:
        primitives.append(
            lambda g, t=t: t.apply_transform(g)
        )

    return primitives

class Operation:
    def apply(self, grid: np.ndarray) -> np.ndarray:
        raise NotImplementedError()


class ExtractObjects(Operation):
    def apply(self, grid):
        return find_objects(grid)


class SelectLargestObject(Operation):
    def apply(self, objects):
        if not objects:
            return None
        return max(objects, key=len)


class ObjectToGrid(Operation):
    def apply(self, obj_pixels_with_grid):
        obj, original_grid = obj_pixels_with_grid

        mask = np.zeros_like(original_grid)
        for r, c in obj:
            mask[r, c] = original_grid[r, c]

        return mask


class Crop(Operation):
    def apply(self, grid):
        return TransformationLibrary.crop_nonzero(grid)


class Rotate90(Operation):
    def apply(self, grid):
        return np.rot90(grid)


class ApplyToObject(Operation):
    def __init__(self, sub_program):
        self.sub_program = sub_program

    def apply(self, grid):
        objects = find_objects(grid)
        result = np.zeros_like(grid)

        for obj in objects:
            mask = np.zeros_like(grid)
            for r, c in obj:
                mask[r, c] = grid[r, c]

            sub = mask
            for op in self.sub_program:
                sub = op.apply(sub)
                if sub is None:
                    break

            if sub is not None:
                result = np.maximum(result, sub)

        return result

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

        # Color mapping detection
        mapping = detect_color_mapping(training_sets)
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
        for t in transforms:
            works = True

            for arcset in training_sets:
                inp = arcset.get_input_data().data()
                out = arcset.get_output_data().data()

                pred = t.apply_transform(inp)
                if pred is None:
                    works = False
                    break

                # allow near-match scoring
                match = safe_match_score(pred, out)

                if match < 0.95:
                    works = False
                    break

            if works:
                return [t.apply_transform(test_input)]
            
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

        primitives = build_dsl_primitives(transforms)
        programs = generate_dsl_programs(primitives, max_depth=3)

        scored_programs = []

        for program in programs:
            total_score = 0
            valid = True

            for arcset in training_sets:
                inp = arcset.get_input_data().data()
                out = arcset.get_output_data().data()

                grid = inp.copy()

                for op in program:
                    grid = op(grid)
                    if grid is None:
                        valid = False
                        break

                if not valid:
                    break

                # KEY FIX: use SAFE scoring instead of exact match
                score = safe_match_score(grid, out)

                # punish wrong shapes heavily
                if grid.shape != out.shape:
                    score -= 1.0

                total_score += score

            if valid:
                scored_programs.append((total_score, program))

        # sort best programs
        scored_programs.sort(reverse=True, key=lambda x: x[0])

        # ===== GENERATE PREDICTIONS =====

        predictions = []

        for score, program in scored_programs[:3]:
            grid = test_input.copy()

            for op in program:
                grid = op(grid)
                if grid is None:
                    break

            if grid is not None:
                predictions.append(grid)

        # fallback
        if not predictions:
            predictions.append(np.zeros_like(test_input))

        return predictions[:3]