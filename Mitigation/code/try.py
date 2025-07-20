import tenseal as ts


bits_scale = 60
# Create TenSEAL context
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=16384,
    # coeff_mod_bit_sizes=[60,40,40,60]
    coeff_mod_bit_sizes=[31, bits_scale, bits_scale, bits_scale, bits_scale, bits_scale,bits_scale,31]
)

# set the scale
context.global_scale = pow(2, bits_scale)

# galois keys are required to do ciphertext rotations
context.generate_galois_keys()
context

enca=ts.ckks_vector(context, [0.005])
encb=ts.ckks_vector(context, [0.002])
encc=ts.ckks_vector(context, [0.004])
encd=ts.ckks_vector(context, [0.001])
ence=(enca*encb)+(encc*encd)
a=ts.ckks_vector(context, [0.005,0.002])
b=ts.ckks_vector(context, [0.004,0.001])
ence=a.dot(b)
print(ence.decrypt()[0])