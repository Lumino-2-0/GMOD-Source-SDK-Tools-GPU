"""Run VVIS regression checks on temporary copies of the supplied BSP and PRT files.

Run with: python tests\vvis_visibility_test.py
VVIS_TEST_EXE selects an executable, and VVIS_KINDERCITY_BSP selects the optional
Kindercity fixture. The large-map test is skipped when that fixture is absent.
"""

import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pvs_diag import find_leaf, load, portals, pvs

EXE = Path(os.environ.get("VVIS_TEST_EXE", ROOT / "VVIS_Bin" / "vvis_gpu.exe"))
KINDERCITY = Path(os.environ.get(
    "VVIS_KINDERCITY_BSP", ROOT / "map_test" / "Kindercity" / "gm_kindercity_night.bsp"
))


def compile_copy(source, directory, options, isa=None):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.name
    shutil.copy2(source, target)
    shutil.copy2(source.with_suffix(".prt"), target.with_suffix(".prt"))
    env = os.environ.copy()
    env["VVIS_GPU_NOUPDATE"] = "1"
    env["NO_COLOR"] = "1"
    env.pop("VVIS_GPU_BACKEND", None)
    env.pop("VVIS_CPU_ISA", None)
    if isa:
        env["VVIS_CPU_ISA"] = isa
    result = subprocess.run(
        [str(EXE), "-noupdate", "-nocolor", "-debug", *options, str(target)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", timeout=1800, check=False,
    )
    if result.returncode or "PVS final:" not in result.stdout:
        raise AssertionError(f"VVIS failed ({result.returncode}):\n{result.stdout}")
    if "-cpu" not in options and "-fast" not in options:
        if "opening-guided sampling" not in result.stdout or "opening-aimed sampling" not in result.stdout:
            raise AssertionError(f"The required raycast passes did not run:\n{result.stdout}")
    return target, result.stdout


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def portal_graph(path):
    adjacency = defaultdict(list)
    for portal_id, (a, b, winding) in enumerate(portals(str(path))):
        normal = None
        for i in range(1, len(winding) - 1):
            candidate = cross(sub(winding[i], winding[0]), sub(winding[i + 1], winding[0]))
            length = math.sqrt(dot(candidate, candidate))
            if length > 1e-7:
                normal = tuple(component / length for component in candidate)
                break
        if normal is None:
            raise ValueError(f"Portal {portal_id} has a degenerate winding")
        edges = []
        for i, point in enumerate(winding):
            edge = sub(winding[(i + 1) % len(winding)], point)
            length = math.sqrt(dot(edge, edge))
            if length > 1e-6:
                inward = cross(normal, edge)
                edges.append((inward, dot(inward, point), 0.004 * length))
        if len(edges) < 3:
            raise ValueError(f"Portal {portal_id} has fewer than three edges")
        plane_dist = dot(normal, winding[0])
        adjacency[a].append((b, portal_id, normal, plane_dist, edges))
        adjacency[b].append((a, portal_id, normal, plane_dist, edges))
    return adjacency


def trace_portal_ray(adjacency, origin, direction, start):
    cluster = start
    current_t = 0.0
    visited = set()
    path = []
    for _ in range(200):
        nearest = None
        for dest, portal_id, normal, plane_dist, edges in adjacency[cluster]:
            denominator = dot(normal, direction)
            if abs(denominator) < 1e-8:
                continue
            t = (plane_dist - dot(normal, origin)) / denominator
            if t <= current_t + 0.001 or t > 22000 or (nearest is not None and t >= nearest[0]):
                continue
            point = tuple(origin[i] + t * direction[i] for i in range(3))
            if all(dot(inward, point) - edge_dist >= margin for inward, edge_dist, margin in edges):
                nearest = (t, dest, portal_id)
        if nearest is None:
            return path
        current_t, cluster, portal_id = nearest
        if (cluster, portal_id) in visited:
            raise AssertionError("Portal ray entered a cycle")
        visited.add((cluster, portal_id))
        path.append((cluster, portal_id))
    raise AssertionError("Portal ray exceeded the step limit")


class BackendVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EXE.is_file():
            raise FileNotFoundError(f"Build VVIS first or set VVIS_TEST_EXE: {EXE}")
        source = ROOT / "map_test" / "map_test_vis.bsp"
        cls.temp = tempfile.TemporaryDirectory(prefix="vvis-backend-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cases = {
            "mixed": ([], None),
            "gpu": (["-gpuonly"], None),
            "opencl": (["-opencl", "-gpuonly"], None),
            "cpu": (["-nogpu"], None),
            "sse2": (["-nogpu"], "sse2"),
            "valve": (["-cpu"], None),
            "fast": (["-fast"], None),
        }
        cls.results = {}
        for name, (options, isa) in cases.items():
            path, output = compile_copy(source, Path(cls.temp.name) / name, options, isa)
            _, _, _, vis = load(path)
            cls.results[name] = (vis, output)

    def test_ray_engines_produce_the_same_visibility_lump(self):
        reference = self.results["cpu"][0]
        for name in ("mixed", "gpu", "opencl", "sse2"):
            with self.subTest(engine=name):
                output = self.results[name][1]
                if name == "opencl" and "Engines: OpenCL" not in output:
                    self.skipTest("No usable OpenCL GPU was detected")
                if name == "gpu" and "no CPU threads" not in output:
                    self.skipTest("No usable GPU was detected")
                self.assertEqual(reference, self.results[name][0])

    def test_reference_and_fast_bound_on_small_map(self):
        gpu, valve, fast = (self.results[name][0] for name in ("mixed", "valve", "fast"))
        n = pvs(gpu, 0)[0]
        self.assertEqual(197, n)
        missing = extra = outside_fast = 0
        for cluster in range(n):
            gpu_set = pvs(gpu, cluster)[1]
            valve_set = pvs(valve, cluster)[1]
            fast_set = pvs(fast, cluster)[1]
            missing += len(valve_set - gpu_set)
            extra += len(gpu_set - valve_set)
            outside_fast += len(gpu_set - fast_set)
        self.assertLessEqual(missing, 18)
        self.assertEqual(0, extra)
        self.assertEqual(0, outside_fast)


class KindercityVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not KINDERCITY.is_file() or not KINDERCITY.with_suffix(".prt").is_file():
            raise unittest.SkipTest("Kindercity BSP/PRT fixture is not available")
        if not EXE.is_file():
            raise FileNotFoundError(f"Build VVIS first or set VVIS_TEST_EXE: {EXE}")
        cls.temp = tempfile.TemporaryDirectory(prefix="vvis-kindercity-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        target, _ = compile_copy(KINDERCITY, Path(cls.temp.name) / "raycast", [])
        fast, _ = compile_copy(KINDERCITY, Path(cls.temp.name) / "fast", ["-fast"])
        cls.planes, cls.nodes, cls.leafs, cls.vis = load(target)
        _, _, _, cls.fast = load(fast)
        cls.adjacency = portal_graph(KINDERCITY.with_suffix(".prt"))

    def point_cluster(self, point):
        leaf = self.leafs[find_leaf(self.planes, self.nodes, point)]
        self.assertFalse(leaf[0] & 1, f"Line intersects a solid BSP leaf at {point}")
        self.assertGreaterEqual(leaf[1], 0, f"Point has no visibility cluster: {point}")
        return leaf[1]

    def test_visible_witnesses_through_both_doors(self):
        # (position, eye offset, pitch, yaw, yaw offset, pitch offset, distance, source, target)
        cases = [
            ((10224.857422, 9093.758789, -7808.968750), 0, 3.371607, 177.728134, -4, -16, 472, 1417, 1423),
            ((10224.857422, 9093.758789, -7808.968750), 28, 3.371607, 177.728134, -4, 4, 2620, 1417, 2059),
            ((10241.0, 9093.758789, -7808.968750), 0, 3.371607, 177.728134, -4, -3, 464, 760, 1423),
            ((10272.0, 9093.758789, -7808.968750), 0, 3.371607, 177.728134, -3, -4, 550, 760, 1423),
            ((10272.0, 9093.758789, -7808.968750), 0, 3.371607, 177.728134, 2, -3, 1016, 760, 1576),
            ((10272.0, 9093.758789, -7808.968750), 0, 3.371607, 177.728134, 2.5, -3.5, 6180, 760, 2406),
            ((10272.0, 9093.758789, -7808.968750), 0, 3.371607, 177.728134, 2.5, -11, 8300, 760, 2437),
            ((10272.815430, 9328.208008, -7808.968750), 0, 8.139062, 173.135849, 12, 28, 484, 758, 1675),
            ((10272.815430, 9328.208008, -7808.968750), 28, 8.139062, 173.135849, 8, 24, 536, 758, 1468),
            ((10272.815430, 9328.208008, -7808.968750), 64, 8.139062, 173.135849, 8, 24, 604, 758, 1468),
        ]
        for base, height, pitch, yaw, dy, dp, distance, expected_source, expected_target in cases:
            with self.subTest(position=base, height=height, target=expected_target):
                origin = (base[0], base[1], base[2] + height)
                a, b = math.radians(yaw + dy), math.radians(pitch + dp)
                direction = (math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), -math.sin(b))
                source = self.point_cluster(origin)
                self.assertEqual(expected_source, source, "This test requires the supplied Kindercity build")
                for step in range(2, distance + 1, 2):
                    point = tuple(origin[i] + step * direction[i] for i in range(3))
                    target = self.point_cluster(point)
                self.assertEqual(expected_target, target, "The witness landed in an unexpected cluster")
                self.assertTrue(target in pvs(self.fast, source)[1], f"{source} -> {target} is outside the -fast bound")
                self.assertTrue(target in pvs(self.vis, source)[1], f"Visible cluster {source} -> {target} was culled")
                self.assertTrue(source in pvs(self.vis, target)[1], f"The PVS is asymmetric for {source} <-> {target}")

    def test_sampled_portal_rays_through_the_reported_openings(self):
        sites = [
            ((10224.857422, 9093.758789, -7808.968750), 177.728134, 3.371607, 1417, {4759, 4761}),
            ((10272.0, 9093.758789, -7808.968750), 177.728134, 3.371607, 760, {4759, 4761}),
            ((10272.815430, 9328.208008, -7808.968750), 173.135849, 8.139062, 758, {4706}),
        ]
        for origin, yaw, pitch, expected_source, required_portals in sites:
            with self.subTest(origin=origin):
                source = self.point_cluster(origin)
                self.assertEqual(expected_source, source)
                visible = pvs(self.vis, source)[1]
                fast = pvs(self.fast, source)[1]
                reached = set()
                missing = set()
                matching_rays = 0
                for dy in range(-16, 17, 2):
                    for dp in range(-18, 5, 2):
                        y, p = math.radians(yaw + dy), math.radians(pitch + dp)
                        direction = (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))
                        path = trace_portal_ray(self.adjacency, origin, direction, source)
                        if not required_portals.issubset({portal_id for _, portal_id in path}):
                            continue
                        matching_rays += 1
                        for cluster, _ in path:
                            if cluster in fast:
                                reached.add(cluster)
                                if cluster not in visible:
                                    missing.add(cluster)
                self.assertGreater(matching_rays, 0, "No sampled ray crossed the expected openings")
                self.assertGreater(len(reached), 20, "The sampled rays did not reach enough clusters")
                self.assertFalse(missing, f"Clusters missing from the PVS: {sorted(missing)}")

    def test_valve_confirmed_visibility_behind_first_window(self):
        source = self.point_cluster((10224.857422, 9093.758789, -7808.968750))
        target = self.point_cluster((6684.0, 9269.0, -8547.0))
        self.assertEqual((1417, 2220), (source, target), "This test requires the supplied Kindercity build")
        self.assertTrue(target in pvs(self.fast, source)[1], f"Reference {source} -> {target} is outside the -fast bound")

        directory = Path(self.temp.name) / "valve-trace"
        directory.mkdir(parents=True, exist_ok=True)
        target_bsp = directory / KINDERCITY.name
        shutil.copy2(KINDERCITY, target_bsp)
        shutil.copy2(KINDERCITY.with_suffix(".prt"), target_bsp.with_suffix(".prt"))
        env = os.environ.copy()
        env["VVIS_GPU_NOUPDATE"] = "1"
        env["NO_COLOR"] = "1"
        result = subprocess.run(
            [str(EXE), "-noupdate", "-nocolor", "-threads", "12", "-trace", str(source), str(target), str(target_bsp)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", timeout=1800, check=False,
        )
        self.assertEqual(0, result.returncode, result.stdout)
        self.assertIn("Dumped cluster trace", result.stdout, "Valve's recursive flow did not confirm the witness")
        self.assertTrue(target_bsp.with_suffix(".lin").is_file(), "The CPU portal trace was not written")
        self.assertTrue(target in pvs(self.vis, source)[1], f"GPU PVS omitted {source} -> {target}, confirmed by Valve")

    def test_affected_clusters_are_not_replaced_by_fast_visibility(self):
        for cluster in (1417, 760, 758):
            with self.subTest(cluster=cluster):
                refined = pvs(self.vis, cluster)[1]
                fast = pvs(self.fast, cluster)[1]
                self.assertLessEqual(refined, fast)
                self.assertLess(len(refined), len(fast) // 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)