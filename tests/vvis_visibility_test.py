"""Run VVIS regression checks on temporary copies of the supplied BSP and PRT files.

Run with: python tests\vvis_visibility_test.py
VVIS_TEST_EXE selects an executable, and VVIS_KINDERCITY_BSP selects the optional
Kindercity fixture. The large-map test is skipped when that fixture is absent.
"""

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from datetime import datetime, timezone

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
        if ("opening-guided sampling" not in result.stdout or "opening-aimed sampling" not in result.stdout
                or "portal-chain opening sampling" not in result.stdout):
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


class BuildDateTests(unittest.TestCase):
    def test_banner_uses_executable_link_date(self):
        if not EXE.is_file():
            self.fail(f"Build VVIS first or set VVIS_TEST_EXE: {EXE}")
        with tempfile.TemporaryDirectory(prefix="vvis-build-date-") as temp:
            directory = Path(temp)
            executable = directory / "vvis_gpu.exe"
            image = bytearray(EXE.read_bytes())
            self.assertEqual(b"MZ", image[:2])
            pe_offset = struct.unpack_from("<I", image, 0x3c)[0]
            self.assertEqual(b"PE\0\0", image[pe_offset:pe_offset + 4])
            actual_timestamp = struct.unpack_from("<I", image, pe_offset + 8)[0]
            actual_date = datetime.fromtimestamp(actual_timestamp, timezone.utc)
            months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
            actual_label = f"{months[actual_date.month - 1]} {actual_date.day:02} {actual_date.year:04} UTC"
            fixed_timestamp = int(datetime(2020, 1, 2, 12, 0, tzinfo=timezone.utc).timestamp())
            bsp = directory / "map_test_vis.bsp"
            shutil.copy2(ROOT / "map_test" / "map_test_vis.bsp", bsp)
            shutil.copy2(ROOT / "map_test" / "map_test_vis.prt", bsp.with_suffix(".prt"))
            for timestamp, label in ((actual_timestamp, actual_label), (fixed_timestamp, "Jan 02 2020 UTC"), (0, "unknown")):
                struct.pack_into("<I", image, pe_offset + 8, timestamp)
                executable.write_bytes(image)
                for colored in (False, True):
                    with self.subTest(timestamp=timestamp, colored=colored):
                        env = os.environ.copy()
                        env["VVIS_GPU_NOUPDATE"] = "1"
                        env.pop("NO_COLOR", None)
                        env.pop("FORCE_COLOR", None)
                        options = ["-noupdate", "-fast"]
                        if colored:
                            env["FORCE_COLOR"] = "1"
                        else:
                            options.append("-nocolor")
                        result = subprocess.run(
                            [str(executable), *options, str(bsp)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", timeout=60, check=False,
                        )
                        self.assertEqual(0, result.returncode, result.stdout)
                        self.assertIn("PVS final:", result.stdout)
                        self.assertIn(label, result.stdout)
                        if timestamp == 0:
                            self.assertIn("Could not read the executable build date", result.stdout)
                        else:
                            self.assertNotIn("Could not read the executable build date", result.stdout)
                        if colored:
                            self.assertIn("\x1b[", result.stdout)

    def test_usage_formats_debug_percentage(self):
        if not EXE.is_file():
            self.fail(f"Build VVIS first or set VVIS_TEST_EXE: {EXE}")
        with tempfile.TemporaryDirectory(prefix="vvis-usage-") as temp:
            bsp = Path(temp) / "map_test_vis.bsp"
            shutil.copy2(ROOT / "map_test" / "map_test_vis.bsp", bsp)
            env = os.environ.copy()
            env["VVIS_GPU_NOUPDATE"] = "1"
            env["NO_COLOR"] = "1"
            env.pop("FORCE_COLOR", None)
            result = subprocess.run(
                [str(EXE), "-noupdate", "-nocolor", "-unknown-option", str(bsp)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", timeout=60, check=False,
            )
            self.assertNotEqual(0, result.returncode)
            self.assertIn('Unknown option "-unknown-option"', result.stdout)
            self.assertIn("progress bar, % and time", result.stdout)
            self.assertIn("Main GPU only (CPU fallback if unavailable)", result.stdout)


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

    def assert_reference_and_fast_bound(self, gpu, valve, fast, expected_clusters, max_missing):
        n = pvs(gpu, 0)[0]
        self.assertEqual(expected_clusters, n)
        missing = extra = outside_fast = 0
        for cluster in range(n):
            gpu_set = pvs(gpu, cluster)[1]
            valve_set = pvs(valve, cluster)[1]
            fast_set = pvs(fast, cluster)[1]
            missing += len(valve_set - gpu_set)
            extra += len(gpu_set - valve_set)
            outside_fast += len(gpu_set - fast_set)
        self.assertLessEqual(missing, max_missing)
        self.assertEqual(0, extra)
        self.assertEqual(0, outside_fast)

    def test_reference_and_fast_bound_on_small_map(self):
        gpu, valve, fast = (self.results[name][0] for name in ("mixed", "valve", "fast"))
        self.assert_reference_and_fast_bound(gpu, valve, fast, 197, 18)

    def test_other_maps_against_valve(self):
        cases = [("gm_teste_vvis", 449, 714)]
        if (ROOT / "map_test" / "campaign_1.bsp").is_file() and (ROOT / "map_test" / "campaign_1.prt").is_file():
            cases.append(("campaign_1", 74, 8))
        for name, clusters, max_missing in cases:
            with self.subTest(map=name):
                source = ROOT / "map_test" / f"{name}.bsp"
                rows = []
                for mode, options in (("raycast", []), ("valve", ["-cpu"]), ("fast", ["-fast"])):
                    path, _ = compile_copy(source, Path(self.temp.name) / name / mode, options)
                    rows.append(load(path)[3])
                self.assert_reference_and_fast_bound(*rows, clusters, max_missing)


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

    def test_broken_wall_sightlines(self):
        # Angles are offsets from the reported view direction, in degrees.
        sites = [
            ((10387.508789, 9280.331055, -8000.968750), 9.753431, -141.332748, 805),
            ((10213.574219, 9068.016602, -8000.971680), 4.382175, -145.275208, 1453),
            ((10288.278320, 9137.004883, -8000.971680), 4.514175, -145.275208, 807),
            ((10305.976562, 9239.968750, -8000.971680), 3.895327, -142.616455, 807),
        ]
        for position, pitch, yaw, expected_source in sites:
            for height in (0, 28, 64):
                with self.subTest(position=position, height=height):
                    origin = (position[0], position[1], position[2] + height)
                    source = self.point_cluster(origin)
                    self.assertEqual(expected_source, source, "This test requires the supplied Kindercity build")
                    visible = pvs(self.vis, source)[1]
                    fast = pvs(self.fast, source)[1]
                    reached = set()
                    missing = set()
                    for dy in range(-38, 39, 2):
                        for dp in range(-26, 27, 2):
                            y, p = math.radians(yaw + dy), math.radians(pitch + dp)
                            direction = (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))
                            path = trace_portal_ray(self.adjacency, origin, direction, source)
                            for cluster, _ in path:
                                if cluster in fast:
                                    reached.add(cluster)
                                    if cluster not in visible:
                                        missing.add(cluster)
                    self.assertTrue(reached, "The sampled rays did not reach any clusters")
                    self.assertFalse(missing, f"Visible clusters missing from {source}: {sorted(missing)}")

    def test_broken_wall_building_witnesses(self):
        cases = [
            ((10288.278320, 9137.004883, -8000.971680), 4.514175, -145.275208, 8, -6,
             (3096.266840, 2494.643501, -7747.032694), 807, 2773, {2707, 4835, 4837, 4924}),
            ((10305.976562, 9239.968750, -8000.971680), 3.895327, -142.616455, -4, -6,
             (1138.487419, 3198.900260, -7597.495180), 807, 2818, {2707, 4835, 4837, 4922}),
            ((10305.976562, 9239.968750, -8000.971680), 3.895327, -142.616455, 12, -4,
             (4081.941572, 1982.481834, -7983.505066), 807, 2881, {2707, 4835, 4837, 4924}),
        ]
        for origin, pitch, yaw, dy, dp, witness, expected_source, expected_target, required_portals in cases:
            with self.subTest(origin=origin, target=expected_target):
                source, target = self.point_cluster(origin), self.point_cluster(witness)
                self.assertEqual((expected_source, expected_target), (source, target))
                y, p = math.radians(yaw + dy), math.radians(pitch + dp)
                direction = (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))
                path = trace_portal_ray(self.adjacency, origin, direction, source)
                self.assertTrue(required_portals.issubset({portal_id for _, portal_id in path}))
                self.assertIn(target, {cluster for cluster, _ in path}, "The witness is not on the portal ray")
                self.assertTrue(target in pvs(self.fast, source)[1], f"{source} -> {target} is outside -fast")
                self.assertTrue(target in pvs(self.vis, source)[1], f"Visible cluster {source} -> {target} was culled")
                self.assertTrue(source in pvs(self.vis, target)[1], f"The PVS is asymmetric for {source} <-> {target}")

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
        for cluster in (1417, 760, 758, 805, 807, 1453):
            with self.subTest(cluster=cluster):
                refined = pvs(self.vis, cluster)[1]
                fast = pvs(self.fast, cluster)[1]
                self.assertLessEqual(refined, fast)
                self.assertLess(len(refined), len(fast) // 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)