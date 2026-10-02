Texture2DArray textureLUT : register(t0);
Texture2DArray texture1 : register(t1);
Texture2DArray texture2 : register(t2);
Texture2DArray textureBEER : register(t3);
SamplerState samLinear : register(s0);
SamplerState samLinear2 : register(s1);
SamplerState samLinear3 : register(s2);
SamplerState samLinearBEER : register(s3);
cbuffer IntBuffer : register(b3)
{
    int CompositorState; // Integer value passed from C++
};
// TODO: This needs to be tidied up, but I am too tired to do so
float4 main(float4 position : SV_POSITION, float3 tex : TEXCOORD) : SV_TARGET
{
    float4 outFragColor;
    float2 outputLut = textureLUT.Sample(samLinear3, tex).rg;		
    if (outputLut.x >= 0.0f && outputLut.x <= 1.0f && outputLut.y >= 0.0f && outputLut.y <= 1.0f){
        if(CompositorState == 1){      // show the idle screen      
                float x = outputLut.x*0.5;//*2;
                float y = 1.0-outputLut.y;
                outFragColor = float4(textureBEER.Sample(samLinearBEER, float3(x,y, tex.z)).rgb, 1.0f);
        }else{
            if(tex.x < 0.5){
                outFragColor = float4(texture1.Sample(samLinear, float3(outputLut.x, 1.0-outputLut.y, tex.z)).rgb, 1.0f);
            }else{
                outFragColor = float4(texture2.Sample(samLinear2, float3(outputLut.x, 1.0-outputLut.y, tex.z)).rgb, 1.0f);                                        
            }
        }
    }else
    outFragColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
    return outFragColor;
}