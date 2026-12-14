// flow_cpu_ray.cpp
//
// CPU raycast engine, SSE2 build (runs on every x64 CPU), AVX2 dispatch and the
// winding edge table. See flow_cpu_ray.h.
//
// The project is compiled with /fp:fast; this file and flow_cpu_ray_avx2.cpp are
// compiled with /fp:precise (see the vcxproj) and the pragmas below forbid FMA
// contraction, so the float math matches the GPU kernels (-fmad=false) exactly.

#pragma float_control( precise, on )
#pragma fp_contract( off )

#include <intrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "flow_cpu_ray.h"

namespace FlowCpuSSE2
{
#include "flow_cpu_ray_impl.h"
}

namespace FlowCpuAVX2
{
void RaycastRange( const RayKernelArgs &a, unsigned long long begin, unsigned long long end );
}

// AVX2 usable: CPU flag (CPUID leaf 7, EBX bit 5) and YMM state saved by the OS (XCR0).
static bool CpuHasAVX2( void )
{
	int r[4];
	__cpuid( r, 0 );
	if ( r[0] < 7 )
		return false;
	__cpuid( r, 1 );
	const bool osxsave = ( r[2] & ( 1 << 27 ) ) != 0;
	const bool avx = ( r[2] & ( 1 << 28 ) ) != 0;
	if ( !osxsave || !avx )
		return false;
	if ( ( _xgetbv( 0 ) & 6 ) != 6 )
		return false;
	__cpuidex( r, 7, 0 );
	return ( r[1] & ( 1 << 5 ) ) != 0;
}

FlowCPU_RaycastRangeFn FlowCPU_GetRaycastRange( bool *pbAVX2 )
{
	const char *isa = getenv( "VVIS_CPU_ISA" );
	const bool forceSSE2 = isa && !_stricmp( isa, "sse2" );
	const bool avx2 = !forceSSE2 && CpuHasAVX2();
	if ( pbAVX2 )
		*pbAVX2 = avx2;
	return avx2 ? &FlowCpuAVX2::RaycastRange : &FlowCpuSSE2::RaycastRange;
}

void FlowCPU_BuildEdgeTable( const GPUPortal *portals, int numPortals, const float *windingPts,
	float edgeEps, float *outEdges )
{
	for ( int i = 0; i < numPortals; i++ )
	{
		const GPUPortal &gp = portals[i];
		const int n = gp.winding_count;
		const float *w = windingPts + (size_t)gp.winding_start * 3;
		float *e = outEdges + (size_t)gp.winding_start * 4;
		for ( int k = 0; k < n; ++k )
		{
			const int k1 = ( k + 1 == n ) ? 0 : k + 1;
			const float e0 = w[k1*3+0] - w[k*3+0], e1 = w[k1*3+1] - w[k*3+1], e2 = w[k1*3+2] - w[k*3+2];
			e[k*4+0] = e0;
			e[k*4+1] = e1;
			e[k*4+2] = e2;
			e[k*4+3] = edgeEps * sqrtf( e0*e0 + e1*e1 + e2*e2 );
		}
	}
}

static float PortalArea( const GPUPortal &portal, const float *points )
{
	const float *w = points + (size_t)portal.winding_start * 3;
	float area = 0.0f;
	for ( int i = 1; i + 1 < portal.winding_count; i++ )
	{
		const float ax = w[i*3] - w[0], ay = w[i*3+1] - w[1], az = w[i*3+2] - w[2];
		const float bx = w[(i+1)*3] - w[0], by = w[(i+1)*3+1] - w[1], bz = w[(i+1)*3+2] - w[2];
		area += ( ay*bz - az*by ) * portal.plane_normal[0] +
			( az*bx - ax*bz ) * portal.plane_normal[1] +
			( ax*by - ay*bx ) * portal.plane_normal[2];
	}
	return fabsf( area ) * 0.5f;
}

struct GuideCandidates
{
	float areas[RAY_MAX_GUIDE_OPENINGS];
	float centers[RAY_MAX_GUIDE_OPENINGS][3];
	int openings[RAY_MAX_GUIDE_OPENINGS];
	int count;
};

static const int MAX_CHAIN_SPLITS = 2;

static bool ProjectInsidePortal( const GPUPortal &portal, const float position[3],
	const float *points, const float *edges, float projected[3] )
{
	const float d = position[0] * portal.plane_normal[0] + position[1] * portal.plane_normal[1] +
		position[2] * portal.plane_normal[2] - portal.plane_dist;
	if ( fabsf( d ) <= 0.01f )
		return false;
	for ( int axis = 0; axis < 3; axis++ )
		projected[axis] = position[axis] - d * portal.plane_normal[axis];
	return FlowCpuSSE2::PointInWinding( points, edges, &portal, projected ) != 0;
}

static void AddGuideCandidate( const GPUPortal &source, const GPUPortal &opening, int index,
	float sourceArea, float area, const float *points, const float *edges, GuideCandidates &candidates )
{
	if ( area <= 0.0f || area >= sourceArea * 0.25f )
		return;
	float point[3];
	if ( !ProjectInsidePortal( source, opening.origin, points, edges, point ) )
		return;
	for ( int g = 0; g < candidates.count; g++ )
	{
		const float x = point[0] - candidates.centers[g][0], y = point[1] - candidates.centers[g][1], z = point[2] - candidates.centers[g][2];
		if ( x*x + y*y + z*z < 0.0001f )
			return;
	}
	int pos = 0;
	while ( pos < candidates.count && candidates.areas[pos] <= area )
		pos++;
	if ( pos == RAY_MAX_GUIDE_OPENINGS )
		return;
	if ( candidates.count < RAY_MAX_GUIDE_OPENINGS )
		candidates.count++;
	for ( int g = candidates.count - 1; g > pos; g-- )
	{
		candidates.areas[g] = candidates.areas[g-1];
		candidates.openings[g] = candidates.openings[g-1];
		memcpy( candidates.centers[g], candidates.centers[g-1], sizeof( candidates.centers[g] ) );
	}
	candidates.areas[pos] = area;
	candidates.openings[pos] = index;
	memcpy( candidates.centers[pos], point, sizeof( point ) );
}

static void AddChainCandidate( const GPUPortal &source, const GPUPortal &opening, int index,
	float area, const GuideCandidates &direct, GuideCandidates &candidates )
{
	for ( int g = 0; g < direct.count; g++ )
		if ( ( direct.openings[g] >> 1 ) == ( index >> 1 ) )
			return;
	for ( int g = 0; g < candidates.count; g++ )
		if ( ( candidates.openings[g] >> 1 ) == ( index >> 1 ) )
			return;

	const float x = opening.origin[0] - source.origin[0];
	const float y = opening.origin[1] - source.origin[1];
	const float z = opening.origin[2] - source.origin[2];
	// Prioritize openings by apparent area rather than tiny nearby slivers.
	const float score = area / ( 1.0f + x*x + y*y + z*z );
	int pos = 0;
	while ( pos < candidates.count && candidates.areas[pos] >= score )
		pos++;
	if ( pos == RAY_MAX_GUIDE_OPENINGS )
		return;
	if ( candidates.count < RAY_MAX_GUIDE_OPENINGS )
		candidates.count++;
	for ( int g = candidates.count - 1; g > pos; g-- )
	{
		candidates.areas[g] = candidates.areas[g-1];
		candidates.openings[g] = candidates.openings[g-1];
		memcpy( candidates.centers[g], candidates.centers[g-1], sizeof( candidates.centers[g] ) );
	}
	candidates.areas[pos] = score;
	candidates.openings[pos] = index;
	memcpy( candidates.centers[pos], opening.origin, sizeof( opening.origin ) );
}

static bool CollectChainCandidates( const GPUPortal *portals, int numPortals, const GPULeaf *leafs,
	int numLeafs, const int *leafPortals, const float *points, const float *edges,
	int sourceIndex, int leafIndex, int previousPortal, const float forward[3], float sourceArea,
	float previousDistance, int depth, const GuideCandidates &direct, GuideCandidates &candidates )
{
	if ( leafIndex < 0 || leafIndex >= numLeafs )
		return false;
	const GPUPortal &source = portals[sourceIndex];
	const GPULeaf &leaf = leafs[leafIndex];
	for ( int k = 0; k < leaf.portals_count; k++ )
	{
		const int index = leafPortals[leaf.portals_start + k];
		if ( index < 0 || index >= numPortals )
			return false;
		if ( ( index >> 1 ) == ( sourceIndex >> 1 ) || ( index >> 1 ) == ( previousPortal >> 1 ) )
			continue;
		const GPUPortal &portal = portals[index];
		const float area = PortalArea( portal, points );
		if ( area <= 0.0f )
			continue;
		const float x = portal.origin[0] - source.origin[0];
		const float y = portal.origin[1] - source.origin[1];
		const float z = portal.origin[2] - source.origin[2];
		const float distance = x*forward[0] + y*forward[1] + z*forward[2];
		if ( distance <= previousDistance + 0.01f )
			continue;
		if ( area < sourceArea * 0.25f )
		{
			AddChainCandidate( source, portal, index, area, direct, candidates );
			continue;
		}
		if ( depth >= MAX_CHAIN_SPLITS )
			continue;
		const float alignment = portal.plane_normal[0]*forward[0] + portal.plane_normal[1]*forward[1] +
			portal.plane_normal[2]*forward[2];
		float projected[3];
		if ( alignment >= 0.75f && ProjectInsidePortal( source, portal.origin, points, edges, projected ) &&
			!CollectChainCandidates( portals, numPortals, leafs, numLeafs, leafPortals, points, edges,
				sourceIndex, portal.leaf, index, forward, sourceArea, distance, depth + 1, direct, candidates ) )
			return false;
	}
	return true;
}

static int AppendGuideSamples( const GPUPortal &source, const GPUPortal *portals,
	const GuideCandidates &candidates, float *points, const float *edges, int firstPoint, bool aimed )
{
	int next = firstPoint;
	for ( int g = 0; g < candidates.count; g++, next++ )
	{
		const float *center = aimed ? portals[candidates.openings[g]].origin : candidates.centers[g];
		memcpy( points + (size_t)next * 3, center, sizeof( candidates.centers[g] ) );
	}

	// Aim points near the opening's edges also cover narrow oblique sightlines.
	for ( int level = 0; level < ( aimed ? 2 : 1 ) && next - firstPoint < RAY_MAX_GUIDES; level++ )
	{
		for ( int feature = 0; feature < 8 && next - firstPoint < RAY_MAX_GUIDES; feature++ )
		{
			for ( int g = 0; g < candidates.count && next - firstPoint < RAY_MAX_GUIDES; g++ )
			{
				const GPUPortal &opening = portals[candidates.openings[g]];
				const int vertex = feature & 3;
				if ( vertex >= opening.winding_count )
					continue;
				const float *w = points + (size_t)opening.winding_start * 3;
				const int other = ( vertex + 1 ) % opening.winding_count;
				float point[3];
				const float inset = aimed && level == 0 ? 0.995f : 0.9f;
				for ( int axis = 0; axis < 3; axis++ )
				{
					const float edgePoint = feature < 4 ? ( w[vertex*3+axis] + w[other*3+axis] ) * 0.5f : w[vertex*3+axis];
					point[axis] = opening.origin[axis] + inset * ( edgePoint - opening.origin[axis] );
				}
				if ( !aimed )
				{
					const float d = point[0] * source.plane_normal[0] + point[1] * source.plane_normal[1] +
						point[2] * source.plane_normal[2] - source.plane_dist;
					for ( int axis = 0; axis < 3; axis++ )
						point[axis] -= d * source.plane_normal[axis];
				}
				if ( !FlowCpuSSE2::PointInWinding( points, edges, aimed ? &opening : &source, point ) )
					continue;
				bool duplicate = false;
				for ( int p = firstPoint; p < next; p++ )
				{
					const float x = point[0] - points[p*3], y = point[1] - points[p*3+1], z = point[2] - points[p*3+2];
					if ( x*x + y*y + z*z < 0.0001f )
						duplicate = true;
				}
				if ( !duplicate )
				{
					memcpy( points + (size_t)next * 3, point, sizeof( point ) );
					next++;
				}
			}
		}
	}
	return next - firstPoint;
}

int FlowCPU_BuildPortalGuides( GPUPortal *portals, int numPortals, const GPULeaf *leafs,
	int numLeafs, const int *leafPortals, float *points, const float *edges, int firstPoint )
{
	int next = firstPoint;
	for ( int i = 0; i + 1 < numPortals; i += 2 )
	{
		GPUPortal &source = portals[i];
		const float sourceArea = PortalArea( source, points );
		GuideCandidates direct = {}, bridged = {};
		for ( int side = 0; side < 2 && sourceArea > 0.0f; side++ )
		{
			const int leaf = portals[i + side].leaf;
			if ( leaf < 0 || leaf >= numLeafs )
				return -1;
			const GPULeaf &l = leafs[leaf];
			for ( int k = 0; k < l.portals_count; k++ )
			{
				const int q = leafPortals[l.portals_start + k];
				if ( q < 0 || q >= numPortals )
					return -1;
				if ( ( q >> 1 ) == ( i >> 1 ) )
					continue;
				const GPUPortal &neighbor = portals[q];
				const float area = PortalArea( neighbor, points );
				if ( area <= 0.0f )
					continue;
				AddGuideCandidate( source, neighbor, q, sourceArea, area, points, edges, direct );

				// A parallel BSP split can separate the large source portal from the doorway.
				const float alignment = source.plane_normal[0] * neighbor.plane_normal[0] +
					source.plane_normal[1] * neighbor.plane_normal[1] + source.plane_normal[2] * neighbor.plane_normal[2];
				const float distance = neighbor.origin[0] * source.plane_normal[0] +
					neighbor.origin[1] * source.plane_normal[1] + neighbor.origin[2] * source.plane_normal[2] - source.plane_dist;
				if ( fabsf( alignment ) < 0.75f || fabsf( distance ) <= 0.01f )
					continue;
				const int nextLeaf = neighbor.leaf;
				if ( nextLeaf < 0 || nextLeaf >= numLeafs )
					return -1;
				const GPULeaf &next = leafs[nextLeaf];
				for ( int j = 0; j < next.portals_count; j++ )
				{
					const int r = leafPortals[next.portals_start + j];
					if ( r < 0 || r >= numPortals )
						return -1;
					if ( ( r >> 1 ) == ( i >> 1 ) || ( r >> 1 ) == ( q >> 1 ) )
						continue;
					const GPUPortal &opening = portals[r];
					const float openingArea = PortalArea( opening, points );
					if ( openingArea <= 0.0f || openingArea >= sourceArea * 0.25f )
						continue;
					float intermediate[3];
					if ( ProjectInsidePortal( neighbor, opening.origin, points, edges, intermediate ) )
						AddGuideCandidate( source, opening, r, sourceArea, openingArea, points, edges, bridged );
				}
			}
		}
		portals[i].guide_start = portals[i+1].guide_start = next;
		const int directCount = AppendGuideSamples( source, portals, direct, points, edges, next, false );
		portals[i].guide_count = portals[i+1].guide_count = directCount;
		next += directCount;
		portals[i].bridge_guide_start = portals[i+1].bridge_guide_start = next;
		const int bridgeCount = AppendGuideSamples( source, portals, bridged, points, edges, next, false );
		portals[i].bridge_guide_count = portals[i+1].bridge_guide_count = bridgeCount;
		next += bridgeCount;
		portals[i].aim_guide_start = portals[i+1].aim_guide_start = next;
		const int aimCount = AppendGuideSamples( source, portals, direct, points, edges, next, true );
		portals[i].aim_guide_count = portals[i+1].aim_guide_count = aimCount;
		next += aimCount;

		GuideCandidates chained = {};
		for ( int side = 0; side < 2 && sourceArea > 0.0f; side++ )
		{
			const GPUPortal &forward = portals[i + side];
			if ( !CollectChainCandidates( portals, numPortals, leafs, numLeafs, leafPortals, points, edges,
				i, forward.leaf, i, forward.plane_normal, sourceArea, 0.0f, 0, direct, chained ) )
				return -1;
		}
		portals[i].chain_guide_start = portals[i+1].chain_guide_start = next;
		const int chainCount = AppendGuideSamples( source, portals, chained, points, edges, next, true );
		portals[i].chain_guide_count = portals[i+1].chain_guide_count = chainCount;
		next += chainCount;
	}
	return next - firstPoint;
}
