import java.net.URI;
import java.net.http.*;
import java.io.IOException;
import java.time.Duration;

/** Java 21. Returns the JSON envelope. Supply a raw token and pre-serialized JSON bodies. */
public final class Ampere {
    private final HttpClient http = HttpClient.newHttpClient();
    private final String base, tenant, project, token;
    public Ampere(String base, String tenant, String project, String token) {
        this.base=base; this.tenant=tenant; this.project=project; this.token=token;
    }
    private String post(String path,String json) throws IOException, InterruptedException {
        var req = HttpRequest.newBuilder(URI.create(base+"/"+path)).timeout(Duration.ofSeconds(30))
            .header("Authorization","Bearer "+token).header("X-Ampere-Tenant",tenant)
            .header("X-Gitlab-Project",project).header("Content-Type","application/json")
            .POST(HttpRequest.BodyPublishers.ofString(json)).build();
        var res=http.send(req,HttpResponse.BodyHandlers.ofString());
        if (res.statusCode()!=200) throw new IOException("HTTP "+res.statusCode());
        return res.body();
    }
    public String search(String json) throws IOException, InterruptedException {return post("search",json);}
    public String upsert(String json) throws IOException, InterruptedException {return post("vectors",json);}
    public String graphify(String json) throws IOException, InterruptedException {return post("graphify",json);}
}
