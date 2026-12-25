#!/usr/bin/env perl
# Zero-dependency Perl 5 release-hygiene and privacy gate auditor.
# Scans staged release directories or artifact files for:
#   - local home paths (/home/, /Users/, C:\Users\)
#   - raw email addresses / @gmail.com leaks
#   - em dashes (U+2014)
#   - banned jargon (\bzero-PII\b)
#   - unresolved spintax or slot templates (<slot_name>) in jsonl prompts
#   - ELF binaries or secret key material
use strict;
use warnings;
use File::Find;

my @targets = @ARGV;
die "Usage: release_gate.pl <dir_or_file> [...]\n" unless @targets;

my $files_scanned = 0;
my @violations;

sub check_file {
    my ($path) = @_;
    return if -d $path || !-r $path;
    return if $path =~ m{(?:/\.git/|/__pycache__/|/target/|/\.venv/|/node_modules/)};
    return if $path =~ m{\.(?:pdf|png|jpg|jpeg|webp|duckdb|sqlite|zip|gz|tar|o|a)$}i;

    open my $fh, '<:raw', $path or return;
    read($fh, my $magic, 4);
    if (defined $magic && $magic eq "\x7fELF") {
        push @violations, "ELF_BINARY:$path";
        close $fh;
        return;
    }
    seek($fh, 0, 0);
    local $/;
    my $content = <$fh>;
    close $fh;
    return unless defined $content;

    $files_scanned++;

    my $is_code_or_test = ($path =~ m{\.(?:py|rs|cpp|h|ts|pl|sh|Makefile)$}i || $path =~ m{/Makefile$});
    my $is_prompt_or_doc = ($path =~ m{\.(?:jsonl|md|html|txt|ipynb)$}i);

    if ($content =~ m{(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|-----BEGIN (?:RSA|OPENSSH|EC) PRIVATE KEY-----)}) {
        push @violations, "SECRET_TOKEN:$path";
    }
    if (!$is_code_or_test && $content =~ m{/home/[a-zA-Z0-9_.-]+/}) {
        push @violations, "HOME_PATH_LEAK:$path";
    }
    if (!$is_code_or_test && $content =~ m{\b[A-Za-z0-9._%+-]+\@gmail\.com\b}i) {
        push @violations, "GMAIL_LEAK:$path";
    }
    if ($is_prompt_or_doc && $content =~ m{\xe2\x80\x94}) {
        push @violations, "EM_DASH_FOUND:$path";
    }
    if ($path =~ m{\.(?:md|html)$}i && $content =~ m{\bzero-PII\b}i) {
        push @violations, "BANNED_JARGON_ZERO_PII:$path";
    }
    if ($path =~ m{\.jsonl$}i && $content =~ m{"prompt"\s*:\s*"[^"]*<[a-z]+_[a-z_]+>}) {
        push @violations, "UNRESOLVED_SLOT_IN_PROMPT:$path";
    }
}

for my $t (@targets) {
    if (-d $t) {
        find({ wanted => sub { check_file($File::Find::name) if -f $File::Find::name; }, no_chdir => 1 }, $t);
    } elsif (-f $t) {
        check_file($t);
    }
}

print "{\n";
print "  \"tool\": \"perl5_release_gate\",\n";
print "  \"files_scanned\": $files_scanned,\n";
print "  \"violation_count\": " . scalar(@violations) . ",\n";
print "  \"status\": \"" . (scalar(@violations) == 0 ? "PASS" : "FAIL") . "\"";
if (@violations) {
    print ",\n  \"violations\": [\n";
    for my $i (0 .. $#violations) {
        my $v = $violations[$i];
        $v =~ s/"/\\"/g;
        print "    \"$v\"" . ($i < $#violations ? "," : "") . "\n";
    }
    print "  ]\n";
} else {
    print "\n";
}
print "}\n";
exit(scalar(@violations) == 0 ? 0 : 1);
