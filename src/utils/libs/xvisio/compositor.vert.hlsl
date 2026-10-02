cbuffer PerApplication : register(b0)
{
    matrix projectionMatrix;
}

cbuffer PerFrame : register(b1)
{
    matrix viewMatrix;
}

cbuffer PerObject : register(b2)
{
    matrix worldMatrix;
}
struct VOut
{
    float4 position : SV_POSITION;
    float3 tex : TEXCOORD;
};

VOut main(float4 position : POSITION, float3 tex : TEXCOORD)
{
    VOut output;

    matrix wvp = mul(projectionMatrix, mul(viewMatrix, worldMatrix));
    output.position = float4(position.xyz, 1.0f);
    output.tex = tex;
    
    return output;
}
