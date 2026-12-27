"""Compare every locked file with study/HASHES.txt, and the plan and code of the extensions with study/ext/HASHES_EXT.txt. The image features and AlleNoise files in data_real are not part of this check."""
import hashlib
for n,g in(('locked files','study/HASHES.txt'),('extension files','study/ext/HASHES_EXT.txt')):
    L=[l.split() for l in open(g) if l.strip()]; bad=[f for h,f in L if hashlib.sha256(open(f.lstrip('*'),'rb').read()).hexdigest()!=h]
    print(len(L),n,'checked, that differ:',bad or 'none'); assert not bad
