Texture2D<float4> inputLeft : register(t0);
Texture2D<float4> inputRight : register(t1);

SamplerState samplerLeft : register(s0);
SamplerState samplerRight : register(s1);

cbuffer ShaderVals : register(b0)
{
    float4x4 deltaLeft;
    float4x4 deltaRight;
    float4x4 projection;
    float4x4 invProjection;
    int imageWidth;
    int imageHeight;
    int reprojEnabled;
    int padding;
    float imageDepth;
    float padding1; // padding to 16 bytes
    float padding2;
    float padding3;
};
RWTexture2D<float4> outputLeft : register(u0);
RWTexture2D<float4> outputRight : register(u1);
/*
float2 ResolveTemporalWarpingTest(float2 inputUV, float4x4 DeltaPose)
{    
    float planeDepth = 0.5;  // more stable default than 0.05
    float4 unitPlaneNormal = float4(0.0, 0.0, 1.0, 0.0); // Z-forward plane

    // Step 1: Reconstruct a point on the Z-plane in view space
    float4 F = float4(inputUV.x, inputUV.y, planeDepth, 1.0);
    float4 O = mul(DeltaPose, float4(0.0, 0.0, 0.0, 1.0)); // Final pose origin

    float4 P = mul(invProjection, F);  // View ray in view space
    P /= P.w; // Ensure homogeneous divide if needed
    P = mul(DeltaPose, P);             // Transform into previous world space

    float4 V = P - O;  // Unnormalized view vector
    float s = dot(unitPlaneNormal, V);
    float EPSILON = 1e-5;
    s = abs(s) < EPSILON ? EPSILON : s;

    float4 t = (dot(unitPlaneNormal, O) / s); // Solve plane intersection
    float4 OP = V * t; // Scaled vector to intersection

    float4 OriginPixel = mul(projection, OP); // Reproject
    return OriginPixel.xy / OriginPixel.w;
}*/

/* OwO, what's this? The same reprojection that's in the hololens/hololens 2? 
*/
// This can only be improved by replacing the Z with the per pixel depthh from the depth buffer
float2 ResolveTemporalWarpingTest(float2 inputUV, float4x4 DeltaPose)
{
    float2 uvNDC = inputUV * 2.0 - 1.0;
    float z = 1.0;
    float4 currClip = float4(uvNDC.xy * z, z, 1.0);
//    float4 currClip = float4(uvNDC.xy, 1.0, 1.0);
    float4 viewPos = mul(invProjection, currClip);
    viewPos /= viewPos.w;
    float4 prevViewPos = mul(DeltaPose, viewPos);
    float4 prevClip = mul(projection, prevViewPos);
    float2 prevNDC = prevClip.xy / prevClip.w;
    float2 prevUV = prevNDC * 0.5 + 0.5;
    return prevUV;
}

[numthreads(16, 16, 1)]
// Desaturate the input, the result is returned in output
void csMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (reprojEnabled == 1)
    {
        float4x4 deltaTest =
        {
            1.0f, 0.0f, 0.0f, 0.0f,
              0.0f, 1.0f, 0.0f, 0.0f,
              0.0f, 0.0f, 1.0f, 0.0f,
              0.0f, 0.0f, 0.0f, 1.0f
        }; // No delta transform
    // For now, this will be a direct copy just to test the system is together, 
    // and the late stage reprojection is working
        float width = imageWidth;
        float height = imageHeight;
        float2 texCoord = float2(dispatchThreadId.x / width, dispatchThreadId.y / height);
    //shift the texCoord to be within -1 to 1
        texCoord.x = (texCoord.x * 2) - 1;
        texCoord.y = (texCoord.y * 2) - 1;
        float2 texCoordTest = ResolveTemporalWarpingTest(texCoord, deltaLeft);
    //re-normalize the projected coordinate back to 0 to 1
        texCoordTest.x = (texCoordTest.x + 1) / 2;
        texCoordTest.y = (texCoordTest.y + 1) / 2;
        float4 colorLeft = float4(0.0, 0.0, 0.0, 1.0); //we default to black
        float4 colorRight = float4(0.0, 0.0, 0.0, 1.0);
    // hard clipping
        if (texCoordTest.x >= 0.0 && texCoordTest.x <= 1.0 && texCoordTest.y >= 0.0 && texCoordTest.y <= 1.0)
        {
            colorLeft = inputLeft.SampleLevel(samplerLeft, texCoordTest, 0);
            colorRight = inputRight.SampleLevel(samplerRight, texCoordTest, 0);
        }
    // Re assign
        outputLeft[dispatchThreadId.xy] = colorLeft;
        outputRight[dispatchThreadId.xy] = colorRight;
    }
    else
    { //directly copy the frames
        float width = imageWidth;
        float height = imageHeight;
        float2 texCoord = float2(dispatchThreadId.x / width, dispatchThreadId.y / height);
        outputLeft[dispatchThreadId.xy] = inputLeft.SampleLevel(samplerLeft, texCoord, 0);
        outputRight[dispatchThreadId.xy] = inputRight.SampleLevel(samplerRight, texCoord, 0);;
    }
}