"""Compare every locked file with study/HASHES.txt. The image features and AlleNoise files in data_real are not part of this check."""
import hashlib
bad=[f for h,f in (l.split() for l in open('study/HASHES.txt') if l.strip()) if hashlib.sha256(open(f,'rb').read()).hexdigest()!=h]
print('locked files that differ:',bad or 'none'); assert not bad
