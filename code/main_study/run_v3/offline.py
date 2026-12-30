"""Was an answer lost because this computer was offline? Such a call never got a reply, so it says nothing about the system and is asked again.
A slow or refused reply (read timeout, HTTP error, empty answer, bad format) stays a system error: one retry, then it counts as wrong."""
import re
NET = re.compile(r"SSLError|SSLEOF|ConnectionError|ConnectTimeout|ProxyError|NameResolution|getaddrinfo|Max retries exceeded|Connection aborted|ConnectionReset")
def lost(err): return bool(err) and bool(NET.search(err)) and not re.search(r"Read timed out|ReadTimeout|HTTP \d\d\d:", err)
def counts(err): return bool(err) and not lost(err)
