"""Complete response bodies and immutable source identities for reconstructible images."""
import hashlib,http.client

class ImageDigestMismatch(ValueError):
    def __init__(self,uri,expected,raw):
        self.uri_sha256=hashlib.sha256(uri.encode()).hexdigest();self.expected=expected
        self.actual=hashlib.sha256(raw).hexdigest();self.received_bytes=len(raw)
        super().__init__('Source image changed or arrived incomplete; digest mismatch; uri_sha256='+self.uri_sha256+
            '; expected_sha256='+str(expected)+'; received_sha256='+self.actual+'; received_bytes='+str(len(raw)))
    def details(self):return {'expected_raw_sha256':self.expected,'received_raw_sha256':self.actual,'received_bytes':self.received_bytes}

def verify_digest(uri,raw,expected):
    if expected and hashlib.sha256(raw).hexdigest()!=expected:raise ImageDigestMismatch(uri,expected,raw)
    return raw

def read_complete_response(response,limit):
    header=response.getheader('Content-Length') if hasattr(response,'getheader') else getattr(response,'headers',{}).get('Content-Length')
    length=int(header) if header and str(header).strip().isdigit() else None
    if getattr(response,'chunked',False):length=None
    if length is not None and length>limit:raise ValueError('Image exceeds configured byte limit')
    raw=response.read(limit+1)
    if len(raw)>limit:raise ValueError('Image exceeds configured byte limit')
    if length is not None and len(raw)!=length:raise http.client.IncompleteRead(raw,max(0,length-len(raw)))
    return raw
