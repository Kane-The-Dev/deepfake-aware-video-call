from realtime.models import create_model_adapter
from realtime.profiles import get_default_profile

profile = get_default_profile()
adapter = create_model_adapter(profile)

print("Profile:", profile.name)
print("Input:", [1, profile.seq_len, 3, profile.input_size, profile.input_size])
print("Threshold:", profile.threshold)
print("Loaded:", adapter.loaded)
print("Status:", adapter.status)
print("Error:", getattr(adapter, "error", None))

assert profile.name == "student_mnv3_gru_s0_v21"
assert profile.seq_len == 12
assert profile.input_size == 224
assert adapter.loaded
assert adapter.status == "loaded"

print("REALTIME MODEL CONTRACT OK")
