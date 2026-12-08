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

int FlowCPU_BuildPortalGuides( GPUPortal *portals, int numPortals, const GPULeaf *leafs,
	int numLeafs, const int *leafPortals, float *points, const float *edges, int firstPoint )
{
	int next = firstPoint;
	for ( int i = 0; i + 1 < numPortals; i += 2 )
	{
		GPUPortal &source = portals[i];
		const float sourceArea = PortalArea( source, points );
		float areas[RAY_MAX_GUIDES];
		float guides[RAY_MAX_GUIDES][3];
		int count = 0;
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
				if ( area <= 0.0f || area >= sourceArea * 0.25f )
					continue;
				const float d = neighbor.origin[0] * source.plane_normal[0] +
					neighbor.origin[1] * source.plane_normal[1] +
					neighbor.origin[2] * source.plane_normal[2] - source.plane_dist;
				if ( fabsf( d ) <= 0.01f )
					continue;
				float point[3];
				for ( int axis = 0; axis < 3; axis++ )
					point[axis] = neighbor.origin[axis] - d * source.plane_normal[axis];
				if ( !FlowCpuSSE2::PointInWinding( points, edges, &source, point ) )
					continue;
				bool duplicate = false;
				for ( int g = 0; g < count; g++ )
				{
					const float x = point[0] - guides[g][0], y = point[1] - guides[g][1], z = point[2] - guides[g][2];
					if ( x*x + y*y + z*z < 0.0001f )
						duplicate = true;
				}
				if ( duplicate )
					continue;
				int pos = 0;
				while ( pos < count && areas[pos] <= area )
					pos++;
				if ( pos == RAY_MAX_GUIDES )
					continue;
				if ( count < RAY_MAX_GUIDES )
					count++;
				for ( int g = count - 1; g > pos; g-- )
				{
					areas[g] = areas[g-1];
					memcpy( guides[g], guides[g-1], sizeof( guides[g] ) );
				}
				areas[pos] = area;
				memcpy( guides[pos], point, sizeof( point ) );
			}
		}
		portals[i].guide_start = portals[i+1].guide_start = next;
		portals[i].guide_count = portals[i+1].guide_count = count;
		for ( int g = 0; g < count; g++, next++ )
			memcpy( points + (size_t)next * 3, guides[g], sizeof( guides[g] ) );
	}
	return next - firstPoint;
}
