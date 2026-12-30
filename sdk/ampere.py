"""Standard library transport. Pass a short-lived token without the Bearer prefix."""
import json
import urllib.request

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Ampere:
    def __init__(self, url, tenant, project, token):
        self.url = url.rstrip('/')
        self.headers = {'Authorization':'Bearer '+token, 'X-Ampere-Tenant':tenant,
                        'X-Gitlab-Project':str(project), 'Content-Type':'application/json'}

    def post(self, route, body):
        request = urllib.request.Request(self.url+'/'+route, json.dumps(body).encode(), self.headers)
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=30) as response:
            return json.load(response)['result']

    def search(self, text, k=5):
        return self.post('search', dict(text=text, k=k))

    def upsert(self, items):
        return self.post('vectors', dict(items=items))

    def graphify(self, graph):
        return self.post('graphify', graph)
