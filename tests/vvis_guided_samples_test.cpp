#include "flow_cpu_ray.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace FlowCpuAVX2
{
void RaycastRange( const RayKernelArgs &, unsigned long long, unsigned long long )
{
	std::fprintf( stderr, "The test must use the SSE2 engine.\n" );
	std::exit( 1 );
}
}

static void Require( bool condition, const char *message )
{
	if ( !condition )
	{
		std::fprintf( stderr, "FAIL: %s\n", message );
		std::exit( 1 );
	}
}

struct Fixture
{
	std::vector<GPUPortal> portals;
	std::vector<GPULeaf> leafs;
	std::vector<int> leafPortals;
	std::vector<float> points;
	std::vector<float> edges;
	int firstGuide;

	explicit Fixture( int openingCount )
		: portals( 2 + openingCount * 2 ), leafs( openingCount + 2 ),
		  points( ( portals.size() * 4 + portals.size() / 2 * RAY_MAX_GUIDES * 4 ) * 3 + 1 ),
		  edges( portals.size() * 4 * 4 ), firstGuide( (int)portals.size() * 4 )
	{
		points.back() = 123456.0f;
		leafs[0].portals_start = (int)leafPortals.size();
		leafs[0].portals_count = 1;
		leafPortals.push_back( 0 );
		leafs[1].portals_start = (int)leafPortals.size();
		leafs[1].portals_count = 1 + openingCount;
		leafPortals.push_back( 1 );
		for ( int i = 0; i < openingCount; i++ )
			leafPortals.push_back( 2 + i * 2 );
		for ( int i = 0; i < openingCount; i++ )
		{
			leafs[i+2].portals_start = (int)leafPortals.size();
			leafs[i+2].portals_count = 1;
			leafPortals.push_back( 3 + i * 2 );
		}
		SetPair( 0, 0.0f, 0.0f, 560.0f, 0.0f, 176.0f, 0, 1 );
	}

	void SetPair( int pair, float x, float y0, float y1, float z0, float z1, int from, int to )
	{
		const float winding[4][3] = { { x, y0, z0 }, { x, y1, z0 }, { x, y1, z1 }, { x, y0, z1 } };
		for ( int side = 0; side < 2; side++ )
		{
			const int index = pair * 2 + side;
			GPUPortal &p = portals[index];
			p.plane_normal[0] = side ? -1.0f : 1.0f;
			p.plane_dist = side ? -x : x;
			p.leaf = side ? from : to;
			p.origin[0] = x;
			p.origin[1] = ( y0 + y1 ) * 0.5f;
			p.origin[2] = ( z0 + z1 ) * 0.5f;
			p.radius = std::sqrt( ( y1 - y0 ) * ( y1 - y0 ) + ( z1 - z0 ) * ( z1 - z0 ) ) * 0.5f;
			p.winding_start = index * 4;
			p.winding_count = 4;
			for ( int vertex = 0; vertex < 4; vertex++ )
				for ( int axis = 0; axis < 3; axis++ )
					points[( p.winding_start + vertex ) * 3 + axis] = winding[side ? 3 - vertex : vertex][axis];
		}
	}

	void SetHorizontalPair( int pair, float z, float x0, float x1, float y0, float y1, int from, int to )
	{
		const float winding[4][3] = { { x0, y0, z }, { x1, y0, z }, { x1, y1, z }, { x0, y1, z } };
		for ( int side = 0; side < 2; side++ )
		{
			const int index = pair * 2 + side;
			GPUPortal &p = portals[index];
			p.plane_normal[2] = side ? 1.0f : -1.0f;
			p.plane_dist = side ? z : -z;
			p.leaf = side ? from : to;
			p.origin[0] = ( x0 + x1 ) * 0.5f;
			p.origin[1] = ( y0 + y1 ) * 0.5f;
			p.origin[2] = z;
			p.radius = std::sqrt( ( x1 - x0 ) * ( x1 - x0 ) + ( y1 - y0 ) * ( y1 - y0 ) ) * 0.5f;
			p.winding_start = index * 4;
			p.winding_count = 4;
			for ( int vertex = 0; vertex < 4; vertex++ )
				for ( int axis = 0; axis < 3; axis++ )
					points[( p.winding_start + vertex ) * 3 + axis] = winding[side ? 3 - vertex : vertex][axis];
		}
	}

	void SetSidePair( int pair, float y, float x0, float x1, float z0, float z1, int from, int to )
	{
		const float winding[4][3] = { { x0, y, z0 }, { x1, y, z0 }, { x1, y, z1 }, { x0, y, z1 } };
		for ( int side = 0; side < 2; side++ )
		{
			const int index = pair * 2 + side;
			GPUPortal &p = portals[index];
			p.plane_normal[1] = side ? 1.0f : -1.0f;
			p.plane_dist = side ? y : -y;
			p.leaf = side ? from : to;
			p.origin[0] = ( x0 + x1 ) * 0.5f;
			p.origin[1] = y;
			p.origin[2] = ( z0 + z1 ) * 0.5f;
			p.radius = std::sqrt( ( x1 - x0 ) * ( x1 - x0 ) + ( z1 - z0 ) * ( z1 - z0 ) ) * 0.5f;
			p.winding_start = index * 4;
			p.winding_count = 4;
			for ( int vertex = 0; vertex < 4; vertex++ )
				for ( int axis = 0; axis < 3; axis++ )
					points[( p.winding_start + vertex ) * 3 + axis] = winding[side ? 3 - vertex : vertex][axis];
		}
	}

	int Build()
	{
		FlowCPU_BuildEdgeTable( portals.data(), (int)portals.size(), points.data(), -0.003f, edges.data() );
		return FlowCPU_BuildPortalGuides( portals.data(), (int)portals.size(), leafs.data(),
			(int)leafs.size(), leafPortals.data(), points.data(), edges.data(), firstGuide );
	}

	bool HasGuide( int portal, float y, float z, bool bridged = false, bool aimed = false, float x = 0.0f ) const
	{
		const GPUPortal &p = portals[portal];
		const int start = aimed ? p.aim_guide_start : bridged ? p.bridge_guide_start : p.guide_start;
		const int count = aimed ? p.aim_guide_count : bridged ? p.bridge_guide_count : p.guide_count;
		for ( int i = 0; i < count; i++ )
		{
			const float *point = &points[( start + i ) * 3];
			if ( std::fabs( point[0] - x ) < 0.001f && std::fabs( point[1] - y ) < 0.002f &&
				std::fabs( point[2] - z ) < 0.002f )
				return true;
		}
		return false;
	}
};

static void TestOpeningSamplesAndRaycast()
{
	Fixture f( 1 );
	f.SetPair( 1, 43.0f, 12.0f, 64.0f, 0.0f, 92.0f, 1, 2 );
	Require( f.Build() >= 9, "one small opening should generate its center, four edge points and four corners" );
	Require( f.portals[0].guide_count == 9, "the large portal should retain all nine guide points" );
	Require( f.portals[0].guide_start == f.portals[1].guide_start &&
		f.portals[0].guide_count == f.portals[1].guide_count, "both directions must share the same points" );
	Require( f.HasGuide( 0, 38.0f, 46.0f ), "the opening center should project onto the large portal" );
	Require( f.HasGuide( 0, 38.0f, 87.4f ), "the upper opening edge should be sampled independently of its corners" );
	Require( f.HasGuide( 0, 14.6f, 46.0f ), "the side of the opening should be sampled independently of its height" );
	Require( f.HasGuide( 0, 38.0f, 91.77f, false, true, 43.0f ), "aim samples should include the upper edge of the opening" );
	Require( f.points.back() == 123456.0f, "guide generation must stay within the allocated point buffer" );

	std::vector<unsigned char> flood( f.portals.size() * 8 );
	std::vector<unsigned int> visible( f.portals.size() * 2 );
	flood[0] = ( 1u << 2 ) | ( 1u << 3 );
	flood[3 * 8] = 1u << 1;
	RayKernelArgs args = {};
	args.portals = f.portals.data();
	args.numPortals = (int)f.portals.size();
	args.leafs = f.leafs.data();
	args.numLeafs = (int)f.leafs.size();
	args.leafPortals = f.leafPortals.data();
	args.windingPts = f.points.data();
	args.windingEdges = f.edges.data();
	args.portalflood = flood.data();
	args.portalvisWords = visible.data();
	args.portalbytes = 8;
	args.samples = 4;
	args.maxSteps = (int)f.leafs.size() + 1;
	args.flags = RAY_FLAG_GUIDED;
	args.ringmask = 5;
	_putenv_s( "VVIS_CPU_ISA", "sse2" );
	bool avx2 = true;
	FlowCPU_RaycastRangeFn raycast = FlowCPU_GetRaycastRange( &avx2 );
	Require( !avx2, "the test must select the SSE2 engine" );
	raycast( args, 0, f.portals.size() * f.portals.size() );
	Require( ( visible[0] & ( 1u << 2 ) ) != 0, "guided rays should reach the forward opening" );
	Require( ( visible[0] & ( 1u << 3 ) ) == 0, "guided rays must not reach its backward-facing portal" );
	Require( ( visible[3 * 2] & ( 1u << 1 ) ) != 0, "guided destination points should also work in the reverse direction" );
	std::vector<unsigned int> aimedVisible( f.portals.size() * 2 );
	args.portalvisWords = aimedVisible.data();
	args.flags = RAY_FLAG_GUIDED | RAY_FLAG_AIMED;
	raycast( args, 0, f.portals.size() * f.portals.size() );
	Require( aimedVisible[0] == 0, "a direction parallel to the source portal must not create visibility" );
}

static void TestGuideSelectionAndLimits()
{
	Fixture coplanar( 1 );
	coplanar.SetPair( 1, 0.0f, 12.0f, 64.0f, 0.0f, 92.0f, 1, 2 );
	Require( coplanar.Build() == 0, "coplanar openings must not generate projected guides" );

	Fixture large( 1 );
	large.SetPair( 1, 43.0f, 20.0f, 300.0f, 10.0f, 98.0f, 1, 2 );
	Require( large.Build() == 0, "an opening at the quarter-area threshold must not be selected" );

	Fixture many( 12 );
	for ( int i = 0; i < 12; i++ )
		many.SetPair( i + 1, 43.0f, 10.0f + i * 40.0f, 22.0f + i * 40.0f, 20.0f, 30.0f, 1, i + 2 );
	Require( many.Build() >= RAY_MAX_GUIDES, "many openings should produce bounded guide sets" );
	Require( many.portals[0].guide_count == RAY_MAX_GUIDES, "the large portal must respect the guide limit" );
	Require( many.portals[0].aim_guide_count <= RAY_MAX_GUIDES, "aim samples must respect the guide limit" );
	for ( int i = 0; i < RAY_MAX_GUIDE_OPENINGS; i++ )
		Require( many.HasGuide( 0, 16.0f + i * 40.0f, 25.0f ), "selected openings must retain their center samples" );
	Require( many.points.back() == 123456.0f, "guide limit must prevent writing past the allocated buffer" );

	Fixture invalid( 1 );
	invalid.SetPair( 1, 43.0f, 12.0f, 64.0f, 0.0f, 92.0f, 1, 2 );
	invalid.portals[0].leaf = 99;
	Require( invalid.Build() == -1, "invalid portal topology must be reported" );
}

static void TestOpeningBehindIntermediatePortal()
{
	Fixture f( 2 );
	f.SetPair( 1, 43.0f, 0.0f, 560.0f, 0.0f, 176.0f, 1, 2 );
	f.SetPair( 2, 115.0f, 12.0f, 64.0f, 0.0f, 92.0f, 2, 3 );
	f.leafPortals = { 0, 1, 2, 3, 4, 5 };
	f.leafs[0] = { 0, 1 };
	f.leafs[1] = { 1, 2 };
	f.leafs[2] = { 3, 2 };
	f.leafs[3] = { 5, 1 };
	Require( f.Build() >= 0, "valid two-hop topology should be accepted" );
	Require( f.HasGuide( 0, 38.0f, 46.0f, true ), "a large intermediate portal must not hide a small opening from guide generation" );
	Require( f.HasGuide( 0, 38.0f, 87.4f, true ), "two-hop guidance should include the upper edge of the opening" );
	Require( f.portals[0].guide_count == 0, "two-hop samples must not alter the direct guide set" );
	Require( f.portals[0].bridge_guide_start == f.portals[1].bridge_guide_start &&
		f.portals[0].bridge_guide_count == f.portals[1].bridge_guide_count, "both directions must share bridged points" );

	std::vector<unsigned char> flood( f.portals.size() * 8 );
	std::vector<unsigned int> visible( f.portals.size() * 2 );
	flood[0] = 1u << 4;
	RayKernelArgs args = {};
	args.portals = f.portals.data();
	args.numPortals = (int)f.portals.size();
	args.leafs = f.leafs.data();
	args.numLeafs = (int)f.leafs.size();
	args.leafPortals = f.leafPortals.data();
	args.windingPts = f.points.data();
	args.windingEdges = f.edges.data();
	args.portalflood = flood.data();
	args.portalvisWords = visible.data();
	args.portalbytes = 8;
	args.samples = 4;
	args.maxSteps = (int)f.leafs.size() + 1;
	args.flags = RAY_FLAG_GUIDED | RAY_FLAG_BRIDGED;
	args.ringmask = 5;
	_putenv_s( "VVIS_CPU_ISA", "sse2" );
	FlowCPU_GetRaycastRange( NULL )( args, 0, f.portals.size() * f.portals.size() );
	Require( ( visible[0] & ( 1u << 4 ) ) != 0, "bridged rays should reach the opening after the intermediate portal" );
	Require( f.points.back() == 123456.0f, "bridged guides must stay within the allocated point buffer" );

	Fixture blocked( 2 );
	blocked.SetPair( 1, 43.0f, 300.0f, 500.0f, 0.0f, 176.0f, 1, 2 );
	blocked.SetPair( 2, 115.0f, 12.0f, 64.0f, 0.0f, 92.0f, 2, 3 );
	blocked.leafPortals = { 0, 1, 2, 3, 4, 5 };
	blocked.leafs[0] = { 0, 1 };
	blocked.leafs[1] = { 1, 2 };
	blocked.leafs[2] = { 3, 2 };
	blocked.leafs[3] = { 5, 1 };
	Require( blocked.Build() >= 0, "valid offset topology should be accepted" );
	Require( blocked.portals[0].bridge_guide_count == 0, "an opening projected outside the intermediate portal should not generate guides" );
}

static void TestOpeningAimedRays()
{
	Fixture f( 2 );
	f.SetPair( 1, 43.0f, 12.0f, 64.0f, 0.0f, 92.0f, 1, 2 );
	f.SetPair( 2, 115.0f, 0.0f, 560.0f, 0.0f, 176.0f, 2, 3 );
	f.leafPortals = { 0, 1, 2, 3, 4, 5 };
	f.leafs[0] = { 0, 1 };
	f.leafs[1] = { 1, 2 };
	f.leafs[2] = { 3, 2 };
	f.leafs[3] = { 5, 1 };
	Require( f.Build() >= 0, "valid aimed-ray topology should be accepted" );
	Require( f.portals[0].aim_guide_count > 0, "the first portal must have opening-aim points" );

	std::vector<unsigned char> flood( f.portals.size() * 8 );
	std::vector<unsigned int> visible( f.portals.size() * 2 );
	flood[0] = ( 1u << 4 ) | ( 1u << 5 );
	flood[5 * 8] = 1u << 1;
	RayKernelArgs args = {};
	args.portals = f.portals.data();
	args.numPortals = (int)f.portals.size();
	args.leafs = f.leafs.data();
	args.numLeafs = (int)f.leafs.size();
	args.leafPortals = f.leafPortals.data();
	args.windingPts = f.points.data();
	args.windingEdges = f.edges.data();
	args.portalflood = flood.data();
	args.portalvisWords = visible.data();
	args.portalbytes = 8;
	args.samples = 4;
	args.maxSteps = (int)f.leafs.size() + 1;
	args.flags = RAY_FLAG_GUIDED | RAY_FLAG_AIMED;
	args.ringmask = 5;
	_putenv_s( "VVIS_CPU_ISA", "sse2" );
	FlowCPU_GetRaycastRange( NULL )( args, 0, f.portals.size() * f.portals.size() );
	Require( ( visible[0] & ( 1u << 4 ) ) != 0, "aimed rays should reach the portal beyond the opening" );
	Require( ( visible[0] & ( 1u << 5 ) ) == 0, "aimed rays must not reach a backward-facing portal" );
	Require( ( visible[5 * 2] & ( 1u << 1 ) ) != 0, "aimed rays should also work in the reverse direction" );
	Require( f.points.back() == 123456.0f, "aim points must stay within the allocated point buffer" );
}

static void TestNarrowObliqueSightline()
{
	Fixture f( 3 );
	f.SetPair( 0, 0.0f, 0.0f, 344.0f, 0.0f, 176.0f, 0, 1 );
	f.SetPair( 1, 72.0f, 232.0f, 288.0f, 0.0f, 92.0f, 1, 2 );
	f.SetPair( 2, 384.0f, 160.0f, 304.0f, 28.0f, 160.0f, 2, 3 );
	f.SetHorizontalPair( 3, -610.0f, 3397.0f, 3628.0f, 292.0f, 566.0f, 3, 4 );
	f.leafPortals = { 0, 1, 2, 3, 4, 5, 6, 7 };
	for ( int leaf = 0; leaf < 5; leaf++ )
	{
		f.leafs[leaf].portals_start = leaf ? leaf * 2 - 1 : 0;
		f.leafs[leaf].portals_count = ( leaf == 0 || leaf == 4 ) ? 1 : 2;
	}
	Require( f.Build() >= 0, "narrow oblique topology should be accepted" );
	std::vector<unsigned char> flood( f.portals.size() * 8 );
	std::vector<unsigned int> visible( f.portals.size() * 2 );
	flood[0] = 1u << 6;
	RayKernelArgs args = {};
	args.portals = f.portals.data(); args.numPortals = (int)f.portals.size();
	args.leafs = f.leafs.data(); args.numLeafs = (int)f.leafs.size();
	args.leafPortals = f.leafPortals.data(); args.windingPts = f.points.data();
	args.windingEdges = f.edges.data(); args.portalflood = flood.data();
	args.portalvisWords = visible.data(); args.portalbytes = 8;
	args.samples = 4; args.maxSteps = (int)f.leafs.size() + 1; args.ringmask = 5;
	_putenv_s( "VVIS_CPU_ISA", "sse2" );
	FlowCPU_RaycastRangeFn raycast = FlowCPU_GetRaycastRange( NULL );
	args.flags = RAY_FLAG_GUIDED;
	raycast( args, 0, f.portals.size() * f.portals.size() );
	Require( ( visible[0] & ( 1u << 6 ) ) == 0, "ordinary guide points should reproduce the narrow-opening miss" );
	args.flags = RAY_FLAG_GUIDED | RAY_FLAG_AIMED;
	raycast( args, 0, f.portals.size() * f.portals.size() );
	Require( ( visible[0] & ( 1u << 6 ) ) != 0, "opening-aimed rays should pass through the narrow oblique sightline" );
}

static void TestPerpendicularOpeningBehindSplits()
{
	Fixture f( 4 );
	f.SetPair( 0, 0.0f, 0.0f, 416.0f, 0.0f, 184.0f, 0, 1 );
	f.SetPair( 1, 43.0f, 0.0f, 344.0f, 0.0f, 184.0f, 1, 2 );
	f.SetPair( 2, 51.0f, 0.0f, 344.0f, 0.0f, 184.0f, 2, 3 );
	f.SetSidePair( 3, 0.0f, 200.0f, 248.0f, 20.0f, 164.0f, 3, 4 );
	f.SetPair( 4, 500.0f, -400.0f, -100.0f, 0.0f, 184.0f, 4, 5 );
	f.leafPortals = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
	for ( int leaf = 0; leaf < 6; leaf++ )
	{
		f.leafs[leaf].portals_start = leaf ? leaf * 2 - 1 : 0;
		f.leafs[leaf].portals_count = ( leaf == 0 || leaf == 5 ) ? 1 : 2;
	}
	Require( f.Build() >= 0, "perpendicular opening topology should be accepted" );
	Require( f.portals[0].chain_guide_count > 0, "a perpendicular opening behind two splits must have chain guides" );
	Require( f.portals[0].chain_guide_start == f.portals[1].chain_guide_start &&
		f.portals[0].chain_guide_count == f.portals[1].chain_guide_count, "both directions must share chain guides" );
	bool foundOpeningCenter = false;
	for ( int g = 0; g < f.portals[0].chain_guide_count; g++ )
	{
		const float *point = &f.points[( f.portals[0].chain_guide_start + g ) * 3];
		if ( std::fabs( point[0] - 224.0f ) < 0.001f && std::fabs( point[1] ) < 0.001f &&
			std::fabs( point[2] - 92.0f ) < 0.001f )
			foundOpeningCenter = true;
	}
	Require( foundOpeningCenter, "the chain guides should contain the small opening's center" );

	std::vector<unsigned char> flood( f.portals.size() * 8 );
	std::vector<unsigned int> visible( f.portals.size() * 2 );
	flood[1] = ( 1u << 0 ) | ( 1u << 1 );
	flood[9 * 8] = 1u << 1;
	RayKernelArgs args = {};
	args.portals = f.portals.data(); args.numPortals = (int)f.portals.size();
	args.leafs = f.leafs.data(); args.numLeafs = (int)f.leafs.size();
	args.leafPortals = f.leafPortals.data(); args.windingPts = f.points.data();
	args.windingEdges = f.edges.data(); args.portalflood = flood.data();
	args.portalvisWords = visible.data(); args.portalbytes = 8;
	args.samples = 4; args.maxSteps = (int)f.leafs.size() + 1; args.ringmask = 5;
	_putenv_s( "VVIS_CPU_ISA", "sse2" );
	FlowCPU_RaycastRangeFn raycast = FlowCPU_GetRaycastRange( NULL );
	args.flags = RAY_FLAG_GUIDED | RAY_FLAG_AIMED;
	raycast( args, 0, f.portals.size() * f.portals.size() );
	Require( ( visible[0] & ( 1u << 8 ) ) == 0, "the original aimed pass should reproduce the missed opening" );
	args.flags = RAY_FLAG_GUIDED | RAY_FLAG_AIMED | RAY_FLAG_CHAIN;
	raycast( args, 0, f.portals.size() * f.portals.size() );
	Require( ( visible[0] & ( 1u << 8 ) ) != 0, "chain-aimed rays should reach the portal beyond the opening" );
	Require( ( visible[0] & ( 1u << 9 ) ) == 0, "chain-aimed rays must not reach a backward-facing portal" );
	Require( ( visible[9 * 2] & ( 1u << 1 ) ) != 0, "chain-aimed rays should also work in reverse" );
	Require( f.points.back() == 123456.0f, "chain guides must stay within the allocated point buffer" );
}

static void ConfigureMixedOpenings( Fixture &f, bool smallBridgedOpening )
{
	f.SetPair( 1, 20.0f, 200.0f, 240.0f, 25.0f, 75.0f, 1, 3 );
	f.SetPair( 2, 43.0f, 0.0f, 560.0f, 0.0f, 176.0f, 1, 2 );
	if ( smallBridgedOpening )
		f.SetPair( 3, 115.0f, 12.0f, 64.0f, 0.0f, 92.0f, 2, 4 );
	else
		f.SetPair( 3, 115.0f, 0.0f, 560.0f, 0.0f, 176.0f, 2, 4 );
	f.leafPortals = { 0, 1, 2, 4, 5, 6, 3, 7 };
	f.leafs[0] = { 0, 1 };
	f.leafs[1] = { 1, 3 };
	f.leafs[2] = { 4, 2 };
	f.leafs[3] = { 6, 1 };
	f.leafs[4] = { 7, 1 };
}

static void TestDirectGuidesRemainUnchanged()
{
	Fixture before( 3 ), after( 3 );
	ConfigureMixedOpenings( before, false );
	ConfigureMixedOpenings( after, true );
	Require( before.Build() >= 0 && after.Build() >= 0, "mixed portal topologies should be accepted" );
	Require( before.portals[0].guide_count > 0, "the direct opening should have guide points" );
	Require( before.portals[0].guide_count == after.portals[0].guide_count, "a bridged opening must not replace direct guide points" );
	for ( int i = 0; i < before.portals[0].guide_count * 3; i++ )
		Require( before.points[before.portals[0].guide_start * 3 + i] == after.points[after.portals[0].guide_start * 3 + i],
			"direct guide coordinates and ordering must remain unchanged" );
	Require( after.portals[0].bridge_guide_count > 0, "the later pass should receive its own bridged points" );
}

int main()
{
	TestOpeningSamplesAndRaycast();
	TestGuideSelectionAndLimits();
	TestOpeningBehindIntermediatePortal();
	TestOpeningAimedRays();
	TestNarrowObliqueSightline();
	TestPerpendicularOpeningBehindSplits();
	TestDirectGuidesRemainUnchanged();
	std::puts( "PASS: guided portal sample tests" );
	return 0;
}