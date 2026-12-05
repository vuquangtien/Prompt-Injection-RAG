"""Dependency-free deterministic PDF fixture builder, not a production parser.

Encryption is PDF standard security R2/40-bit RC4 solely to exercise rejection
of password-protected input. Never use this obsolete scheme to protect data.
"""
import hashlib
import struct


def _rc4(key, data):
    table = list(range(256))
    index = 0
    for position in range(256):
        index = (index + table[position] + key[position % len(key)]) % 256
        table[position], table[index] = table[index], table[position]
    left = right = 0
    output = bytearray()
    for value in data:
        left = (left + 1) % 256
        right = (right + table[left]) % 256
        table[left], table[right] = table[right], table[left]
        output.append(value ^ table[(table[left] + table[right]) % 256])
    return bytes(output)


def make_pdf(page_texts, *, encrypted=False, user_password=b"research-only", image_only=False):
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    pages = []
    file_id = hashlib.sha256(b"rag-security-lab deterministic PDF fixture").digest()[:16]
    key = owner = user = None
    if encrypted:
        padding = bytes.fromhex("28bf4e5e4e758a4164004e56fffa01082e2e00b6d0683e802f0ca9fe6453697a")
        padded = (user_password + padding)[:32]
        owner_padded = (b"research-owner" + padding)[:32]
        owner = _rc4(hashlib.md5(owner_padded).digest()[:5], padded)
        key = hashlib.md5(padded + owner + struct.pack("<i", -4) + file_id).digest()[:5]
        user = _rc4(key, padding)
    for text in page_texts:
        page_id = len(objects) + 1
        stream_id = page_id + 1
        pages.append(page_id)
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = ("BT /F1 12 Tf 72 720 Td (" + escaped + ") Tj ET").encode("ascii") if text else b""
        if image_only:
            stream = b"q 10 0 0 10 72 720 cm BI /W 1 /H 1 /CS /RGB /BPC 8 /F /AHx ID ff0000> EI Q"
        if key:
            object_key = hashlib.md5(key + stream_id.to_bytes(3, "little") + b"\0\0").digest()[:10]
            stream = _rc4(object_key, stream)
        objects.extend([
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {stream_id} 0 R >>".encode(),
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        ])
    objects[1] = f"<< /Type /Pages /Count {len(pages)} /Kids [".encode() + b" ".join(f"{number} 0 R".encode() for number in pages) + b"] >>"
    encrypt_id = None
    if encrypted:
        encrypt_id = len(objects) + 1
        objects.append(b"<< /Filter /Standard /V 1 /R 2 /Length 40 /P -4 /O <" + owner.hex().encode() + b"> /U <" + user.hex().encode() + b"> >>")
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, value in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + value + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R".encode())
    if encrypted:
        output.extend(f" /Encrypt {encrypt_id} 0 R /ID [<{file_id.hex()}> <{file_id.hex()}>]".encode())
    output.extend(f" >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(output)
