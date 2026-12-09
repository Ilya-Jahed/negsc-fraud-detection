"""Package audited code into a separate remote workspace; never git-push."""
from pathlib import Path
import argparse, hashlib, io, json, tarfile

ROOT=Path(__file__).resolve().parents[2]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_sha(path):return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def create(report,out):
    report=Path(report);r=json.loads(report.read_text());assert r['passed']
    folder=Path(__file__).parent
    for name,digest in r['canonical_experiment_code_hashes'].items():assert source_sha(folder/name)==digest,f'Rerun Stage 1: {name} changed'
    for name,digest in r['canonical_baseline_hashes'].items():assert source_sha(ROOT/name)==digest
    assert source_sha(folder/'protocol.json')==r['canonical_protocol_sha256']
    files=[ROOT/name for name in r['baseline_hashes']]
    files += [ROOT/'experiments/__init__.py']
    files += [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix in ['.py','.json','.md','.sh']]
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    manifest={'baseline_hashes':r['baseline_hashes'],'stage1_passed_count':r['passed_count'],
        'stage3_authorized':False,'files':{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    with tarfile.open(out,'w:gz') as archive:
        for p in files:archive.add(p,arcname=p.relative_to(ROOT).as_posix())
        body=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('LAB_BUNDLE_MANIFEST.json');info.size=len(body);archive.addfile(info,io.BytesIO(body))
        archive.add(report,arcname='local_stage1_report.json')
    digest=sha(out);out.with_suffix(out.suffix+'.sha256').write_text(digest+'  '+out.name+'\n',encoding='ascii')
    print(json.dumps({'archive':str(out),'bytes':out.stat().st_size,'sha256':digest,'baseline_unchanged':True,'stage3_enabled':False},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',default='outputs/endpoint_stage1/stage1_report.json');ap.add_argument('--out',default='output/negsc_endpoint_experiment/endpoint_pilot_v2.tar.gz')
    a=ap.parse_args();create(a.report,a.out)
