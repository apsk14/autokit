"""Install compatible scientific wheels for development, not used by solver."""
import urllib.request, json, pathlib, zipfile
root=pathlib.Path(__file__).resolve().parent
for package,version in [('numpy','2.2.6'),('scipy','1.15.3')]:
    dest=root/'.dev_downloads'/package
    dest.mkdir(parents=True,exist_ok=False)
    with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/{version}/json') as r: meta=json.load(r)
    choices=[f for f in meta['urls'] if 'cp312-cp312-manylinux_2_17_x86_64' in f['filename']]
    f=choices[0]
    wheel=dest/f['filename']
    urllib.request.urlretrieve(f['url'],wheel)
    unpack=root/'.dev_packages'/package
    unpack.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(wheel) as z:z.extractall(unpack)
    print(package,unpack,flush=True)
