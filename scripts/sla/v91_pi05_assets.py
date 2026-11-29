"""Finite official pi05-base GCS asset materialization on Core HDD, CPU only.

Pins each GCS generation/CRC32C and available MD5, adds local SHA256.
No model loading, optimizer, GPU, installed packages, cache deletion or daemon.
Weight-license/architecture qualification remains a separate training gate.
"""
import argparse,base64,concurrent.futures,datetime,hashlib,json,os,shutil,time,urllib.parse,urllib.request
from pathlib import Path
from v91_runtime_audit import sha,write

METADATA_SHA='49da29dbcc6fc8ccc6eb63c426f00c210903b4261d2f82a868147826e3e4c8f6'
PREFIX='checkpoints/pi05_base/'

def run(root,attempt='01'):
    import google_crc32c
    out=root/('A_PI05_ASSETS' if attempt=='01' else 'A_PI05_ASSETS_R2');out.mkdir(mode=0o700);start=time.monotonic()
    metadata=root/'A_PI05_GCS_METADATA.json';assert sha(metadata)==METADATA_SHA
    value=json.loads(metadata.read_bytes());items=value['items'];assert not value.get('nextPageToken')
    assert len(items)==29 and sum(int(r['size'])for r in items)==12441749581
    assert shutil.disk_usage(out).free>2*12441749581+32*1024**3
    write(out/'START.json',dict(pid=os.getpid(),time_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        metadata_sha256=METADATA_SHA,official_upstream_commit='215abfb217dbac7d5f1273282331b9b1866c0479',
        source='gs://openpi-assets/checkpoints/pi05_base',files=len(items),bytes=12441749581,
        model_loads=0,optimizer_updates=0,physics_ticks=0,asset_download_threads=2))
    weights=out/'checkpoint';weights.mkdir(mode=0o700)
    def one(row):
        name=row['name'];assert name.startswith(PREFIX)
        relative=Path(name[len(PREFIX):]);assert not relative.is_absolute()and'..'not in relative.parts
        p=weights/relative;p.parent.mkdir(parents=True,exist_ok=True)
        previous=root/'A_PI05_ASSETS/checkpoint'/relative
        encoded=urllib.parse.quote(name,safe='')
        url=f"https://storage.googleapis.com/download/storage/v1/b/openpi-assets/o/{encoded}?alt=media&generation={row['generation']}"
        h=hashlib.sha256();md5=hashlib.md5();crc=google_crc32c.Checksum();size=0
        reuse=attempt=='02'and previous.is_file()and previous.stat().st_size==int(row['size'])
        if reuse:
            with previous.open('rb')as f:
                for block in iter(lambda:f.read(8*1024**2),b''):
                    h.update(block);md5.update(block);crc.update(block);size+=len(block)
        else:
            with urllib.request.urlopen(url,timeout=90)as response,p.open('xb')as f:
                generation=response.headers.get('x-goog-generation')
                if generation is not None:assert generation==row['generation']
                for block in iter(lambda:response.read(8*1024**2),b''):
                    if time.monotonic()-start>1800:raise TimeoutError('Finite asset task wall limit1800s reached')
                    f.write(block);h.update(block);md5.update(block);crc.update(block);size+=len(block)
                f.flush();os.fsync(f.fileno())
        assert size==int(row['size'])and base64.b64encode(crc.digest()).decode()==row['crc32c']
        if'md5Hash'in row:assert base64.b64encode(md5.digest()).decode()==row['md5Hash']
        if reuse:p.symlink_to(previous)
        result=dict(path=str(relative),bytes=size,generation=row['generation'],GCS_md5=row.get('md5Hash'),
            SHA256=h.hexdigest(),crc32c_metadata=row['crc32c'],CRC32C_independently_checked=True,
            previous_complete_file_reused_after_full_checksum=reuse,physical_source_path=str(previous if reuse else p))
        receipt=out/(hashlib.sha256(name.encode()).hexdigest()+'_FILE.json');write(receipt,result)
        print('PINNED_GCS_FILE_VERIFIED',str(relative),size,flush=True);return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
        rows=list(pool.map(one,items))
    write(out/'ACTUAL.json',dict(status='OFFICIAL_PI05_BASE_ALL_GCS_GENERATIONS_CRC32C_AVAILABLE_MD5_SHA256_VERIFIED_NOT_MODEL_QUALIFIED',
        code_sha256=sha(Path(__file__)),metadata_sha256=METADATA_SHA,source='gs://openpi-assets/checkpoints/pi05_base',
        official_source_commit='215abfb217dbac7d5f1273282331b9b1866c0479',members=rows,total_bytes=sum(r['bytes']for r in rows),
        model_loads=0,optimizer_updates=0,physics_ticks=0,neural_model_calls=0,
        remaining=['WEIGHT_LICENSE_SCOPE','MODEL_CONFIG_AND_ALLOWLIST','A0_AND_A3_GATES','REAL_GPU_UPDATE_AND_COLD_RESTORE'],
        wall_seconds=time.monotonic()-start))
    print('OFFICIAL_PI05_ASSETS_COMPLETE',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--attempt',choices=('01','02'),default='01');args=p.parse_args()
    try:run(args.root,args.attempt)
    except Exception as e:
        failure=args.root/('A_PI05_ASSETS'if args.attempt=='01'else'A_PI05_ASSETS_R2')/'FAILURE.json'
        if failure.parent.exists()and not failure.exists():
            write(failure,dict(status='ASSET_TASK_FAILED_NO_AUTOMATIC_RETRY',error_type=type(e).__name__,error=str(e),
                model_loads=0,optimizer_updates=0,physics_ticks=0,partial_files_retained=True))
        raise
