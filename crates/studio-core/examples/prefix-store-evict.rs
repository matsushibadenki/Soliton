//! Opt-in eviction candidate; requires separate qualification before managed-engine adoption.
use std::{
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    path::Path,
};
use studio_core::prefix_store::{Identity, Store};

#[cfg(unix)]
fn send_verified_file(socket: libc::c_int, file: &File) -> io::Result<()> {
    use std::{mem, os::fd::AsRawFd, ptr};
    let mut marker = [1u8];
    let mut data = libc::iovec {
        iov_base: marker.as_mut_ptr().cast(),
        iov_len: marker.len(),
    };
    // cmsghdr provides the alignment needed by CMSG_FIRSTHDR and CMSG_DATA.
    let mut control = [const { mem::MaybeUninit::<libc::cmsghdr>::zeroed() }; 4];
    // SAFETY: message, iovec and aligned control buffer remain live for sendmsg.
    unsafe {
        let mut message: libc::msghdr = mem::zeroed();
        message.msg_iov = &mut data;
        message.msg_iovlen = 1;
        message.msg_control = control.as_mut_ptr().cast();
        message.msg_controllen = libc::CMSG_SPACE(mem::size_of::<libc::c_int>() as _) as _;
        let header = libc::CMSG_FIRSTHDR(&message);
        (*header).cmsg_level = libc::SOL_SOCKET;
        (*header).cmsg_type = libc::SCM_RIGHTS;
        (*header).cmsg_len = libc::CMSG_LEN(mem::size_of::<libc::c_int>() as _) as _;
        ptr::write_unaligned(libc::CMSG_DATA(header).cast(), file.as_raw_fd());
        if libc::sendmsg(socket, &message, 0) == 1 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 6 {
        return Err(
            "Usage: prefix-store-evict ROOT QUOTA_BYTES put|get|open IDENTITY_JSON PAYLOAD_PATH_OR_SOCKET_FD".into(),
        );
    }
    let store = Store::open(Path::new(&args[1]), args[2].parse()?)?;
    let identity: Identity = serde_json::from_slice(&std::fs::read(&args[4])?)?;
    match args[3].as_str() {
        "put" => {
            let mut file = File::open(&args[5])?;
            let n = file.metadata()?.len();
            let eviction = store.put_evicting(&identity, &mut file, n)?;
            println!(
                "{}",
                serde_json::json!({"entry":format!("{}.cache",identity.key()?),"bytes":n,"eviction":eviction})
            );
        }
        "get" => {
            let (file, n) = store.get(&identity)?.ok_or("Cache miss")?;
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut output = options.open(&args[5])?;
            io::copy(&mut file.take(n), &mut output)?;
            output.flush()?;
            output.sync_all()?;
            println!(
                "{}",
                serde_json::json!({"entry":format!("{}.cache",identity.key()?),"bytes":n})
            );
        }
        #[cfg(unix)]
        "open" => {
            let (file, bytes) = store.get(&identity)?.ok_or("Cache miss")?;
            send_verified_file(args[5].parse()?, &file)?;
            println!(
                "{}",
                serde_json::json!({"entry":format!("{}.cache",identity.key()?),"bytes":bytes})
            );
        }
        _ => return Err("Unknown cache operation".into()),
    }
    Ok(())
}
